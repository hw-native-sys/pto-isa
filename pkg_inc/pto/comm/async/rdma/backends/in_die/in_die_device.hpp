/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_DEVICE_HPP
#define PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_DEVICE_HPP

#include <arpa/inet.h>
#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <acl/acl.h>
#ifndef __CCE_AICORE__
#include <driver/ascend_hal_base.h>
#endif
#include "pto/comm/async/rdma/backends/in_die/in_die_api.hpp"

#include "pto/comm/logger/host_log.hpp"

namespace pto::comm::rdma::in_die {

inline bool Checked(const char* operation, int64_t result)
{
    if (result != 0) {
        PTO_HOST_LOG_ERROR("RDMA", "[IN_DIE] " << operation << " failed: " << result);
    }
    return result == 0;
}

inline bool IsSupportedSoc()
{
    const char* name = aclrtGetSocName();
    if (name == nullptr) {
        return false;
    }
    constexpr char a2Prefix[] = "Ascend910B";
    constexpr char a3Prefix[] = "Ascend910_93";
    if (std::strncmp(name, a2Prefix, sizeof(a2Prefix) - 1) == 0) {
        // A2 SoC names have a numeric variant after B. The full name Ascend910B belongs to NPU_ARCH 1001.
        const char variant = name[sizeof(a2Prefix) - 1];
        return variant >= '0' && variant <= '9';
    }
    return std::strncmp(name, a3Prefix, sizeof(a3Prefix) - 1) == 0;
}

inline bool ParseAddress(const std::string& text, rdev& value)
{
    if (inet_pton(AF_INET, text.c_str(), &value.localIp.addr) == 1) {
        value.family = AF_INET;
        return true;
    }
    value.family = AF_INET6;
    return inet_pton(AF_INET6, text.c_str(), &value.localIp.addr6) == 1;
}

inline bool DiscoverAddress(rdev& address)
{
    if (Api().RaGetIfnum == nullptr || Api().RaGetIfaddrs == nullptr) {
        PTO_HOST_LOG_ERROR("RDMA", "[IN_DIE] address query unavailable; specify a local RoCE IP");
        return false;
    }
    RaGetIfattr config{};
    config.phyId = address.phyId;
    config.nicPosition = NETWORK_OFFLINE;
    config.isAll = false;
    unsigned count = 0;
    if (!Checked("RaGetIfnum", Api().RaGetIfnum(&config, &count)) || count == 0 || count > 64) {
        return false;
    }
    std::vector<InterfaceInfo> interfaces(count);
    const unsigned capacity = count;
    if (!Checked("RaGetIfaddrs", Api().RaGetIfaddrs(&config, interfaces.data(), &count)) || count > capacity) {
        return false;
    }
    bool found = false;
    for (unsigned index = 0; index < count; ++index) {
        const auto& info = interfaces[index];
        if (info.family != AF_INET || info.ifaddr.ip.addr.s_addr == INADDR_ANY) {
            continue;
        }
        if (found && address.localIp.addr.s_addr != info.ifaddr.ip.addr.s_addr) {
            PTO_HOST_LOG_ERROR("RDMA", "[IN_DIE] multiple RoCE addresses; specify a local RoCE IP");
            return false;
        }
        address.family = AF_INET;
        address.localIp.addr = info.ifaddr.ip.addr;
        found = true;
    }
    return found;
}

struct Device {
    RaInitConfig ra{};
    rdev address{};
    void* handle{nullptr};
    int32_t logicalId{-1};
    uint32_t users{0};
    bool tsdOwned{false};
    bool raOwned{false};
    bool rdevOwned{false};
    bool closing{false};

    // HCCP deinitializes sockets by local IP. Keep a handle per live domain
    // and deinitialize them only after the last user of this device exits.
    struct ControlSocket {
        void* handle{nullptr};
        uint16_t port{0};
    };
    std::mutex socketMutex;
    std::vector<ControlSocket> sockets;

    void* AcquireSocket(uint16_t port)
    {
        std::lock_guard<std::mutex> lock(socketMutex);
        ControlSocket* idle = nullptr;
        for (auto& socket : sockets) {
            if (socket.port == port) {
                PTO_HOST_LOG_ERROR("RDMA", "[IN_DIE] control port " << port << " is in use on this device");
                return nullptr;
            }
            if (socket.port == 0) {
                idle = &socket;
            }
        }
        if (idle == nullptr) {
            sockets.emplace_back();
            idle = &sockets.back();
            if (!Checked("RaSocketInit", Api().RaSocketInit(NETWORK_OFFLINE, address, &idle->handle)) ||
                idle->handle == nullptr) {
                sockets.pop_back();
                return nullptr;
            }
        }
        idle->port = port;
        return idle->handle;
    }

    bool ReleaseSocket(void*& controlHandle)
    {
        std::lock_guard<std::mutex> lock(socketMutex);
        for (auto& socket : sockets) {
            if (socket.handle == controlHandle && socket.port != 0) {
                socket.port = 0;
                controlHandle = nullptr;
                return true;
            }
        }
        PTO_HOST_LOG_ERROR("RDMA", "[IN_DIE] unknown control socket");
        return false;
    }

    // Mixed host/kernel sources only need the declaration during the AI Core pass.
#ifdef __CCE_AICORE__
    bool Open(bool borrowService, bool hostPoll);
#else
    bool Open(bool borrowService, bool hostPoll)
    {
        if (Api().RaRdevGetHandle(address.phyId, &handle) == 0 && handle != nullptr) {
            // A borrowed rdev may have a background thread consuming the send CQ.
            return !hostPoll && (address.family != 0 || DiscoverAddress(address));
        }
        handle = nullptr;
        if (Api().RaGetIfnum != nullptr) {
            RaGetIfattr query{};
            query.phyId = address.phyId;
            query.nicPosition = NETWORK_OFFLINE;
            unsigned count = 0;
            if (Api().RaGetIfnum(&query, &count) == 0) {
                // HCCL may own an HCCP service before opening its first RoCE
                // device. Own only the rdev created here, not that service.
                return OpenRdev();
            }
        }
        if (borrowService) {
            // Do not start or stop a service whose lifetime belongs to HCCL
            // when its availability cannot be established.
            return false;
        }
        bool perProcess = false;
        if (!Checked(
                "TsdCapabilityGet",
                Api().TsdCapabilityGet(
                    logicalId, TSD_CAPABILITY_MUTIPLE_HCCP, reinterpret_cast<uintptr_t>(&perProcess))) ||
            !perProcess) {
            PTO_HOST_LOG_ERROR("RDMA", "[IN_DIE] process-scoped HCCP service is unavailable");
            return false;
        }
        // Match HCOMM's per-process HDC service. Its lifetime is independent of
        // the ACL context that owns the application's registered GM allocation.
        const std::string option = "--hdcType=" + std::to_string(HDC_SERVICE_TYPE_RDMA_V2);
        ProcExtParam param{option.c_str(), option.size()};
        NetServiceOpenArgs args{&param, 1};
        tsdOwned = Checked("TsdOpenNetService", Api().TsdOpenNetService(logicalId, &args));
        if (!tsdOwned) {
            return false;
        }
        ra.phyId = address.phyId;
        ra.nicPosition = NETWORK_OFFLINE;
        ra.hdcType = HDC_SERVICE_TYPE_RDMA_V2;
        raOwned = Checked("RaInit", Api().RaInit(&ra));
        if (!raOwned) {
            return false;
        }
        return OpenRdev();
    }
#endif

    bool OpenRdev()
    {
        if (address.family == 0 && !DiscoverAddress(address)) {
            return false;
        }
        RdevInitInfo init{};
        init.mode = NETWORK_OFFLINE;
        init.notifyType = NOTIFY;
        init.enabled2mbLite = true;
        // AI QPs use device-side CQs. Reserve Lite send completions for Host QPs on this rdev.
        init.disabledLiteThread = true;
        rdevOwned = Checked("RaRdevInitV2", Api().RaRdevInitV2(init, address, &handle));
        return rdevOwned && handle != nullptr;
    }

    bool Close()
    {
        closing = true;
        while (!sockets.empty()) {
            auto& socket = sockets.back();
            // RaSocketDeinit consumes a valid handle even when service-side cleanup fails.
            // A later close retries that IP with a fresh handle.
            if (!socket.handle &&
                (!Checked("RaSocketInit", Api().RaSocketInit(NETWORK_OFFLINE, address, &socket.handle)) ||
                 socket.handle == nullptr)) {
                return false;
            }
            void* controlHandle = socket.handle;
            socket.handle = nullptr;
            if (!Checked("RaSocketDeinit", Api().RaSocketDeinit(controlHandle))) {
                return false;
            }
            sockets.pop_back();
        }
        if (rdevOwned) {
            if (!Checked("RaRdevDeinit", Api().RaRdevDeinit(handle, NOTIFY))) {
                return false;
            }
            rdevOwned = false;
            handle = nullptr;
        }
        if (raOwned) {
            if (!Checked("RaDeinit", Api().RaDeinit(&ra))) {
                return false;
            }
            raOwned = false;
        }
        if (tsdOwned) {
            if (!Checked("TsdCloseNetService", Api().TsdCloseNetService(logicalId))) {
                return false;
            }
            tsdOwned = false;
        }
        closing = false;
        return true;
    }
};

// Protect both first-open and last-close. An HCCP device borrowed from an existing
// communication domain stays owned by that domain throughout the workspace lifetime.
inline std::mutex deviceMutex;
inline std::map<uint32_t, Device> devices;

inline Device* AcquireDevice(
    const rdev& address, bool* cleanupFailed = nullptr, bool borrowService = false, bool hostPoll = false)
{
    if (cleanupFailed != nullptr) {
        *cleanupFailed = false;
    }
    if (!Api().available) {
        return nullptr;
    }
    int32_t logical = -1;
    int32_t physical = -1;
    if (!Checked("aclrtGetDevice", aclrtGetDevice(&logical)) ||
        !Checked("aclrtGetPhyDevIdByLogicDevId", aclrtGetPhyDevIdByLogicDevId(logical, &physical)) || physical < 0 ||
        static_cast<uint32_t>(physical) != address.phyId) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(deviceMutex);
    Device& device = devices[address.phyId];
    if (device.closing && (device.users != 0 || !device.Close())) {
        if (cleanupFailed != nullptr) {
            *cleanupFailed = true;
        }
        return nullptr;
    }
    if (device.users == 0) {
        device.logicalId = logical;
        device.address = address;
        if (!device.Open(borrowService, hostPoll)) {
            if (device.Close()) {
                devices.erase(address.phyId);
            } else if (cleanupFailed != nullptr) {
                *cleanupFailed = true;
            }
            return nullptr;
        }
    } else if (hostPoll && !device.rdevOwned) {
        return nullptr;
    } else if (
        address.family != 0 && (device.address.family != address.family ||
                                std::memcmp(&device.address.localIp, &address.localIp, sizeof(address.localIp)) != 0)) {
        return nullptr;
    }
    ++device.users;
    return &device;
}

inline bool ReleaseDevice(Device*& device)
{
    if (device == nullptr) {
        return true;
    }
    std::lock_guard<std::mutex> lock(deviceMutex);
    if (device->users == 1) {
        if (!device->Close()) {
            return false;
        }
        devices.erase(device->address.phyId);
    } else {
        --device->users;
    }
    device = nullptr;
    return true;
}

} // namespace pto::comm::rdma::in_die

#endif // PTO_COMM_ASYNC_RDMA_BACKENDS_IN_DIE_DEVICE_HPP
