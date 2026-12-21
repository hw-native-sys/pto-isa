/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_PENDING_TP_QUERIES_HPP
#define PTO_COMM_ASYNC_URMA_PENDING_TP_QUERIES_HPP

#include <array>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

#include "pto/comm/async/urma/urma_hccp_api.hpp"

namespace pto {
namespace comm {
namespace urma {
namespace detail {

struct UrmaTransportQuery {
    hccp::GetTpCfg config{};
    hccp::HccpTpInfo tpInfo{};
    void* asyncRequest{nullptr};
    unsigned int tpInfoCount{1U};
};

// HCCP retains the output addresses until its request has completed. Reserve
// storage before submission so failure cleanup only transfers ownership.
class UrmaPendingTpQueries {
public:
    // Bound both submitted batches and deferred batches before an async call.
    static constexpr uint32_t kCapacity = 16U;
    enum class StorageState : uint32_t { Available = 0U, Reserved, Deferred };

    struct QueryStorage {
        std::vector<UrmaTransportQuery> transportQueries;
        void* context{nullptr};
        uint32_t physicalDevice{0U};
        StorageState state{StorageState::Available};

        bool HasPending() const
        {
            for (const auto& query : transportQueries) {
                if (query.asyncRequest != nullptr) {
                    return true;
                }
            }
            return false;
        }
    };

    static UrmaPendingTpQueries& GetInstance()
    {
        // Do not run SDK calls or release pending outputs from static
        // destructors: the SDK shutdown order is owned by the application.
        static auto* pendingQueries = new UrmaPendingTpQueries;
        return *pendingQueries;
    }

    QueryStorage* Acquire(uint32_t physicalDevice)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ReapLocked(physicalDevice);
        for (auto& storage : storage_) {
            if (storage.state == StorageState::Available) {
                storage.physicalDevice = physicalDevice;
                storage.state = StorageState::Reserved;
                return &storage;
            }
        }
        PTO_HOST_LOG_ERROR("URMA-HCCP", "pending TP query storage limit reached: " << kCapacity);
        return nullptr;
    }

    void ReleaseCompleted(QueryStorage*& storage)
    {
        if (storage == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (storage->HasPending()) {
            PTO_HOST_LOG_ERROR("URMA-HCCP", "cannot release storage of a pending TP query");
            return;
        }
        ClearStorage(*storage);
        storage = nullptr;
    }

    void Defer(QueryStorage*& storage, std::vector<UrmaTransportQuery>& transportQueries, void*& context)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        storage->transportQueries.swap(transportQueries);
        storage->context = std::exchange(context, nullptr);
        storage->state = StorageState::Deferred;
        storage = nullptr;
    }

private:
    UrmaPendingTpQueries() = default;
    std::array<QueryStorage, kCapacity> storage_{};
    std::mutex mutex_;

    static void ClearStorage(QueryStorage& storage)
    {
        std::vector<UrmaTransportQuery>().swap(storage.transportQueries);
        storage.state = StorageState::Available;
    }

    static void PollQueries(QueryStorage& storage)
    {
        for (auto& query : storage.transportQueries) {
            if (query.asyncRequest == nullptr) {
                continue;
            }
            hccp::AsyncReqResult completion{};
            const int result = hccp::GetApi().RaGetAsyncReqResult(query.asyncRequest, &completion);
            if (result == 0) {
                query.asyncRequest = nullptr;
                if (completion.reqResult != 0) {
                    PTO_HOST_LOG_ERROR("URMA-HCCP", "deferred TP query completed with error: " << completion.reqResult);
                }
            } else if (result != hccp::kOthersEagain) {
                PTO_HOST_LOG_ERROR("URMA-HCCP", "deferred TP query polling failed: " << result);
            }
        }
    }

    void ReapLocked(uint32_t physicalDevice)
    {
        // As with live workspaces, their HCCP service must remain initialized.
        // Global SDK reset/deinitialization invalidates its opaque handles.
        for (auto& storage : storage_) {
            if (storage.state != StorageState::Deferred || storage.physicalDevice != physicalDevice) {
                continue;
            }
            PollQueries(storage);
            if (!storage.HasPending()) {
                void* context = std::exchange(storage.context, nullptr);
                const int result = context == nullptr ? 0 : hccp::GetApi().RaCtxDeinit(context);
                if (result != 0) {
                    PTO_HOST_LOG_ERROR("URMA-HCCP", "deferred TP context deinitialization failed: " << result);
                }
                ClearStorage(storage);
            }
        }
    }
};

} // namespace detail
} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_COMM_ASYNC_URMA_PENDING_TP_QUERIES_HPP
