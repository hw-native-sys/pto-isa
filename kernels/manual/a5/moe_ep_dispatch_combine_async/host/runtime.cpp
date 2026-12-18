/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#include "runtime.hpp"
#include "common/contract.hpp"
#include <vector>
#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>
#include <array>
// Select and bind a complete network rail for each peer.
using NetworkPeerLink = pto::comm::urma::detail::PeerLink;
using pto::comm::urma::detail::kCommProtocolUbcCtp;
using pto::comm::urma::detail::kCommProtocolUbcTp;

static bool NetworkCoversRanks(const uint32_t* ranks, uint32_t count, uint32_t world)
{
    if (!ranks || count < world)
        return false;
    for (uint32_t rank = 0; rank < world; ++rank) {
        if (std::find(ranks, ranks + count, rank) == ranks + count)
            return false;
    }
    return true;
}

// CUSTOM instance descriptors omit device location IDs.
static bool NetworkMatchesEndpoint(const EndpointDesc& a, const EndpointDesc& b)
{
    if (a.protocol != b.protocol || a.loc.locType != b.loc.locType || a.commAddr.type != b.commAddr.type)
        return false;
    switch (a.commAddr.type) {
        case COMM_ADDR_TYPE_EID:
            return std::memcmp(a.commAddr.eid, b.commAddr.eid, sizeof(a.commAddr.eid)) == 0;
        case COMM_ADDR_TYPE_IP_V4:
            return std::memcmp(&a.commAddr.addr, &b.commAddr.addr, sizeof(a.commAddr.addr)) == 0;
        case COMM_ADDR_TYPE_IP_V6:
            return std::memcmp(&a.commAddr.addr6, &b.commAddr.addr6, sizeof(a.commAddr.addr6)) == 0;
        case COMM_ADDR_TYPE_ID:
            return a.commAddr.id == b.commAddr.id;
        default:
            return false;
    }
}
struct NetworkRail {
    bool found = false;
    uint32_t layer = 0;
    std::vector<NetworkPeerLink> links;
};

static bool NetworkPickLink(
    HcclComm comm, uint32_t layer, uint32_t rank, uint32_t peer, bool ctpOnly,
    const std::vector<EndpointDesc>* endpoints, NetworkPeerLink& out)
{
    CommLink* links = nullptr;
    uint32_t count = 0;
    if (HcclRankGraphGetLinks(comm, layer, rank, peer, &links, &count) != HCCL_SUCCESS || !links)
        return false;
    for (uint32_t i = 0; i < count; ++i) {
        const auto& link = links[i];
        const auto proto = link.linkAttr.linkProtocol;
        if (proto != kCommProtocolUbcCtp && (ctpOnly || proto != kCommProtocolUbcTp))
            continue;
        if (endpoints && std::none_of(endpoints->begin(), endpoints->end(), [&](const EndpointDesc& ep) {
                return NetworkMatchesEndpoint(link.srcEndpointDesc, ep);
            }))
            continue;
        out = {peer, proto, link.srcEndpointDesc, link.dstEndpointDesc};
        return true;
    }
    return false;
}
static bool NetworkCollectRail(
    HcclComm comm, uint32_t layer, uint32_t rank, uint32_t world, const std::vector<EndpointDesc>* endpoints,
    NetworkRail& out)
{
    std::vector<NetworkPeerLink> links(world);
    for (uint32_t peer = 0; peer < world; ++peer) {
        if (peer != rank && !NetworkPickLink(comm, layer, rank, peer, true, endpoints, links[peer]))
            return false;
    }
    out = {true, layer, std::move(links)};
    return true;
}
static bool NetworkFindCustomRail(
    HcclComm comm, uint32_t layer, uint32_t rank, uint32_t world, CommTopo role, NetworkRail& out)
{
    uint32_t* instances = nullptr;
    uint32_t n = 0;
    RequireHccl(HcclRankGraphGetTopoInstsByLayer(comm, layer, &instances, &n), "query CUSTOM topology instances");
    for (uint32_t i = 0; instances && i < n; ++i) {
        const uint32_t instance = instances[i];
        CommTopo type = COMM_TOPO_RESERVED;
        RequireHccl(HcclRankGraphGetTopoType(comm, layer, instance, &type), "query instance type");
        if (type != role)
            continue;
        uint32_t* ranks = nullptr;
        uint32_t count = 0;
        RequireHccl(HcclRankGraphGetRanksByTopoInst(comm, layer, instance, &ranks, &count), "query instance ranks");
        if (!NetworkCoversRanks(ranks, count, world))
            continue;
        RequireHccl(HcclRankGraphGetEndpointNum(comm, layer, instance, &count), "query endpoint count");
        if (!count)
            continue;
        std::vector<EndpointDesc> endpoints(count);
        RequireHccl(HcclRankGraphGetEndpointDesc(comm, layer, instance, &count, endpoints.data()), "query endpoints");
        if (count > endpoints.size())
            throw std::runtime_error("invalid instance endpoint count");
        endpoints.resize(count);
        if (NetworkCollectRail(comm, layer, rank, world, &endpoints, out))
            return true;
    }
    return false;
}
static bool NetworkAgreeRail(const NetworkRail& rail)
{
    int local = rail.found ? 1 : 0, global = 0;
    RequireMpi(MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD), "agree on rail coverage");
    if (!global)
        return false;
    uint32_t lo = 0, hi = 0;
    RequireMpi(MPI_Allreduce(&rail.layer, &lo, 1, MPI_UINT32_T, MPI_MIN, MPI_COMM_WORLD), "agree on rail layer");
    RequireMpi(MPI_Allreduce(&rail.layer, &hi, 1, MPI_UINT32_T, MPI_MAX, MPI_COMM_WORLD), "agree on rail layer");
    return lo == hi;
}

static UrmaNetworkPlan SelectUrmaNetwork(HcclComm comm, uint32_t rank, uint32_t world)
{
    uint32_t* layerList = nullptr;
    uint32_t layerCount = 0;
    RequireHccl(HcclRankGraphGetLayers(comm, &layerList, &layerCount), "query network layers");
    if (!layerList || !layerCount)
        throw std::runtime_error("no HCCL network layers");
    const std::vector<uint32_t> layers(layerList, layerList + layerCount);
    NetworkRail mesh, clos;
    std::vector<uint32_t> custom;
    for (uint32_t layer : layers) {
        CommTopo type = COMM_TOPO_RESERVED;
        RequireHccl(HcclRankGraphGetTopoTypeByLayer(comm, layer, &type), "query layer topology");
        if (type == COMM_TOPO_CUSTOM) {
            custom.push_back(layer);
            continue;
        }
        if (type != COMM_TOPO_1DMESH && type != COMM_TOPO_CLOS)
            continue;
        NetworkRail& rail = type == COMM_TOPO_CLOS ? clos : mesh;
        if (rail.found)
            continue;
        uint32_t* ranks = nullptr;
        uint32_t n = 0;
        RequireHccl(HcclRankGraphGetRanksByLayer(comm, layer, &ranks, &n), "query layer ranks");
        if (NetworkCoversRanks(ranks, n, world))
            NetworkCollectRail(comm, layer, rank, world, nullptr, rail);
    }
    // Fill missing mesh and Clos routes from the available custom topologies.
    for (CommTopo role : {COMM_TOPO_1DMESH, COMM_TOPO_CLOS}) {
        NetworkRail& rail = role == COMM_TOPO_CLOS ? clos : mesh;
        const NetworkRail& other = role == COMM_TOPO_CLOS ? mesh : clos;
        if (rail.found)
            continue;
        for (uint32_t layer : custom) {
            if (other.found && other.layer == layer)
                continue;
            if (NetworkFindCustomRail(comm, layer, rank, world, role, rail))
                break;
        }
    }
    const bool meshAgreed = NetworkAgreeRail(mesh);
    const bool closAgreed = NetworkAgreeRail(clos);
    UrmaNetworkPlan plan;
    plan.links.resize(size_t(world) * AUTO_CHANNELS_PER_PEER);
    if (meshAgreed && closAgreed && mesh.layer != clos.layer) {
        plan.dualRail = true;
        for (uint32_t peer = 0; peer < world; ++peer) {
            if (peer == rank)
                continue;
            for (uint32_t q = 0; q < AUTO_CHANNELS_PER_PEER; ++q)
                plan.links[size_t(peer) * AUTO_CHANNELS_PER_PEER + q] = (q % 2U ? mesh : clos).links[peer];
        }
        return plan;
    }
    // Fall back to the first eligible per-peer UB link.
    int local = 1;
    for (uint32_t peer = 0; peer < world; ++peer) {
        if (peer == rank)
            continue;
        NetworkPeerLink link{};
        bool found = false;
        for (uint32_t layer : layers) {
            if (NetworkPickLink(comm, layer, rank, peer, true, nullptr, link)) {
                found = true;
                break;
            }
        }
        if (!found) {
            for (uint32_t layer : layers) {
                if (NetworkPickLink(comm, layer, rank, peer, false, nullptr, link)) {
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            local = 0;
            continue;
        }
        for (uint32_t q = 0; q < AUTO_CHANNELS_PER_PEER; ++q)
            plan.links[size_t(peer) * AUTO_CHANNELS_PER_PEER + q] = link;
    }
    int global = 0;
    RequireMpi(MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD), "agree on single network");
    if (!global)
        throw std::runtime_error("no complete EP8 UB path");
    return plan;
}

DeviceBuffer::DeviceBuffer(size_t n) : bytes(n)
{
    if (n)
        RequireAcl(aclrtMalloc(&data, n, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
}
DeviceBuffer::~DeviceBuffer()
{
    if (data)
        aclrtFree(data);
}
void DeviceBuffer::Set(const void* src, size_t n)
{
    if (!data || !src || n > bytes)
        throw std::invalid_argument("DeviceBuffer::Set size/ptr");
    RequireAcl(aclrtMemcpy(data, bytes, src, n, ACL_MEMCPY_HOST_TO_DEVICE), "aclrtMemcpy H2D");
}
bool EpUrmaWorkspace::Init(
    HcclComm comm, uint32_t rank, uint32_t world, void* window, uint64_t windowBytes, void* workspace,
    uint64_t workspaceBytes, const UrmaNetworkPlan& plan)
{
    if (world != kRanks || rank >= world || plan.links.size() != size_t(world) * AUTO_CHANNELS_PER_PEER)
        return false;
    memory_.Configure(comm, rank, world, window, windowBytes, pto::comm::urma::UrmaLayout::PER_PEER);
    channels_.Configure(
        comm, rank, world, pto::comm::urma::UrmaLayout::PER_PEER, 0U,
        pto::comm::urma::UrmaWorkspaceChannels::kDefaultSharedTagPrefix, memory_.MemHandles());
    if (!memory_.BindWorkspace(channels_, 1U, AUTO_CHANNELS_PER_PEER, workspace, workspaceBytes) ||
        !memory_.AllocateNotifyPool() || !memory_.RegisterMemory())
        return false;
    std::vector<HcclChannelDesc> descs;
    descs.reserve(size_t(world - 1U) * AUTO_CHANNELS_PER_PEER);
    for (uint32_t peer = 0; peer < world; ++peer) {
        if (peer == rank)
            continue;
        for (uint32_t q = 0; q < AUTO_CHANNELS_PER_PEER; ++q) {
            const auto& link = plan.links[size_t(peer) * AUTO_CHANNELS_PER_PEER + q];
            if (link.peer != peer)
                return false;
            HcclChannelDesc desc{};
            RequireHccl(HcclChannelDescInit(&desc, 1U), "EP channel descriptor init");
            desc.remoteRank = peer;
            desc.notifyNum = 0U;
            desc.channelProtocol = link.proto;
            desc.localEndpoint = link.localEp;
            desc.remoteEndpoint = link.remoteEp;
            desc.memHandles = memory_.MemHandles();
            desc.memHandleNum = pto::comm::urma::UrmaWorkspaceChannels::kUrmaRegisteredMemCount;
            descs.push_back(desc);
        }
    }
    std::vector<ChannelHandle> handles(descs.size());
    RequireHccl(
        HcclChannelAcquire(comm, COMM_ENGINE_AIV, descs.data(), static_cast<uint32_t>(descs.size()), handles.data()),
        "EP Auto channels");
    // The extractor only exposes a const view of the handle vector. Install the selected
    // endpoints on the mutable workspace only after all channels have been acquired.
    const_cast<std::vector<ChannelHandle>&>(channels_.ChannelHandles()) = std::move(handles);
    std::vector<uint64_t> peerBases;
    if (!memory_.ExtractAndFillUrmaInfo(channels_, peerBases, pto::comm::urma::UrmaCqConsumer::AivSelf) ||
        peerBases.size() != world)
        return false;
    for (uint32_t peer = 0; peer < world; ++peer) {
        if (peer != rank && !peerBases[peer])
            return false;
    }
    return true;
}
static std::unique_ptr<DeviceBuffer> BindPerPeerQueueUrmaRuntime(void* workspace)
{
    // The native URMA owner index is derived from qpIdxBase. The operator
    // assigns one sender to each (peer, channel), so use independent runtime
    // views while sharing the registered SQ/CQ and memory tables.
    using pto::comm::urma::UrmaInfo;
    if (!workspace)
        throw std::invalid_argument("missing URMA workspace");
    UrmaInfo info{};
    RequireAcl(
        aclrtMemcpy(&info, sizeof(info), workspace, sizeof(info), ACL_MEMCPY_DEVICE_TO_HOST),
        "read URMA runtime layout");
    if (info.layout != pto::comm::urma::UrmaLayout::PER_PEER || info.rankCount != kRanks ||
        info.rowsPerPeer != AUTO_CHANNELS_PER_PEER || info.jettiesPerCore != info.rowsPerPeer ||
        !info.gatherRuntimeBase || info.gatherQueueStageCapacity != info.rankCount * info.jettiesPerCore ||
        info.gatherRuntimeStride != pto::comm::urma::detail::GatherRuntimeStride(info.gatherQueueStageCapacity))
        throw std::runtime_error("invalid EP8 URMA runtime layout");
    const size_t stride = info.gatherRuntimeStride;
    const size_t viewsBytes =
        pto::comm::urma::detail::AlignUp(sizeof(UrmaInfo) * kAivs, pto::comm::urma::kCacheLineSize);
    if (stride > (std::numeric_limits<size_t>::max() - viewsBytes) / kAivs)
        throw std::overflow_error("URMA runtime allocation too large");
    std::vector<uint8_t> rows(stride * kAivs);
    RequireAcl(
        aclrtMemcpy(
            rows.data(), stride, reinterpret_cast<void*>(info.gatherRuntimeBase), stride, ACL_MEMCPY_DEVICE_TO_HOST),
        "read initialized URMA runtime row");
    for (uint32_t queue = 1; queue < kAivs; ++queue)
        CopyMemory(rows.data() + size_t(queue) * stride, rows.size() - size_t(queue) * stride, rows.data(), stride);
    auto storage = std::make_unique<DeviceBuffer>(viewsBytes + rows.size());
    auto* base = static_cast<uint8_t*>(storage->data);
    std::array<UrmaInfo, kAivs> views{};
    for (uint32_t queue = 0; queue < kAivs; ++queue) {
        views[queue] = info;
        views[queue].gatherRuntimeBase = reinterpret_cast<uint64_t>(base + viewsBytes + size_t(queue) * stride);
    }
    RequireAcl(
        aclrtMemcpy(base, viewsBytes, views.data(), sizeof(views), ACL_MEMCPY_HOST_TO_DEVICE),
        "bind per-peer queue URMA views");
    RequireAcl(
        aclrtMemcpy(base + viewsBytes, rows.size(), rows.data(), rows.size(), ACL_MEMCPY_HOST_TO_DEVICE),
        "initialize per-peer queue URMA runtime");
    return storage;
}
MpiSession::MpiSession(int* argc, char*** argv)
{
    RequireMpi(MPI_Init(argc, argv), "MPI_Init");
    RequireMpi(MPI_Comm_rank(MPI_COMM_WORLD, &rank), "MPI_Comm_rank");
    RequireMpi(MPI_Comm_size(MPI_COMM_WORLD, &world), "MPI_Comm_size");
    if (world != static_cast<int>(kRanks)) {
        MPI_Finalize();
        throw std::runtime_error("EP8 requires exactly 8 ranks");
    }
}
MpiSession::~MpiSession() { MPI_Finalize(); }
HcclRootInfo MpiSession::BroadcastRoot() const
{
    HcclRootInfo root{};
    if (rank == 0)
        RequireHccl(HcclGetRootInfo(&root), "HcclGetRootInfo");
    RequireMpi(MPI_Bcast(&root, static_cast<int>(sizeof(root)), MPI_BYTE, 0, MPI_COMM_WORLD), "MPI_Bcast root");
    return root;
}
EpCommunication::~EpCommunication()
{
    // Release HCCL channels before their registered buffers and workspace go out of scope.
    if (comm)
        HcclCommDestroy(comm);
}

std::unique_ptr<EpCommunication> OpenCommunication(uint32_t rank, const HcclRootInfo& root, uint64_t windowBytes)
{
    if (rank >= kRanks || !windowBytes || windowBytes > UINT32_MAX)
        throw std::invalid_argument("invalid EP rank or communication window size");
    auto ep = std::make_unique<EpCommunication>();
    RequireHccl(HcclCommInitRootInfo(kRanks, &root, rank, &ep->comm), "HcclCommInitRootInfo");
    ep->window = std::make_unique<DeviceBuffer>(static_cast<size_t>(windowBytes));
    const auto network = SelectUrmaNetwork(ep->comm, rank, kRanks);
    ep->dualRail = network.dualRail;
    uint64_t managerBytes = 0;
    RequireAcl(
        pto::comm::urma::UrmaWorkspaceManager::GetWorkspaceSize(
            kRanks, &managerBytes, pto::comm::urma::UrmaLayout::PER_PEER, 1U, AUTO_CHANNELS_PER_PEER),
        "UrmaWorkspaceManager::GetWorkspaceSize");
    if (!managerBytes || managerBytes > SIZE_MAX)
        throw std::overflow_error("invalid URMA workspace size");
    ep->metadata = std::make_unique<DeviceBuffer>(static_cast<size_t>(managerBytes));
    if (!ep->urma.Init(
            ep->comm, rank, kRanks, ep->window->data, ep->window->bytes, ep->metadata->data, ep->metadata->bytes,
            network))
        throw std::runtime_error("URMA workspace initialization failed");
    ep->queues = BindPerPeerQueueUrmaRuntime(ep->urma.GetWorkspaceAddr());
    return ep;
}

void RankRuntime::Init(const MpiSession& mpi, int firstDevice, uint64_t windowBytes)
{
    if (aclInitialized || firstDevice < 0 || mpi.rank < 0 || firstDevice > INT32_MAX - mpi.rank)
        throw std::invalid_argument("invalid device selection");
    RequireAcl(aclInit(nullptr), "aclInit");
    aclInitialized = true;
    uint32_t deviceCount = 0;
    RequireAcl(aclrtGetDeviceCount(&deviceCount), "aclrtGetDeviceCount");
    const int id = firstDevice + mpi.rank;
    if (static_cast<uint32_t>(id) >= deviceCount)
        throw std::invalid_argument("device index exceeds visible device count");
    RequireAcl(aclrtSetDevice(id), "aclrtSetDevice");
    device = id;
    const auto root = mpi.BroadcastRoot();
    RequireAcl(aclrtCreateStream(&stream), "aclrtCreateStream");
    dispatch = OpenCommunication(static_cast<uint32_t>(mpi.rank), root, windowBytes);
}

RankRuntime::~RankRuntime()
{
    if (stream)
        aclrtSynchronizeStream(stream);
    dispatch.reset();
    if (stream)
        aclrtDestroyStream(stream);
    if (device >= 0)
        aclrtResetDevice(device);
    if (aclInitialized)
        aclFinalize();
}
