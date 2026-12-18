/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_URMA_WORKSPACE_EXTRACT_IMPL_HPP
#define PTO_COMM_ASYNC_URMA_WORKSPACE_EXTRACT_IMPL_HPP

namespace pto {
namespace comm {
namespace urma {

inline bool UrmaWorkspaceExtract::ExtractAndFillUrmaInfo()
{
    if (channels_.IsSharedCq()) {
        return BuildSharedUrmaInfo();
    }
    UrmaPeerInfoTables tables(static_cast<size_t>(CtxRowCount()), static_cast<size_t>(TargetRowCount()));

    const bool extracted = IsPerPeer() ? ExtractPerPeerInfo(tables) : ExtractSharedPoolInfo(tables);
    if (!extracted) {
        return false;
    }
    if (!CtxRowsAreDistinctQueues(tables.wqList, tables.cqList)) {
        return false;
    }
    if (!InitializeAsyncQueueState(tables)) {
        return false;
    }
    peerBaseAddrs_.resize(rankCount_);
    for (uint32_t peer = 0; peer < rankCount_; ++peer) {
        peerBaseAddrs_[peer] = tables.memList[TargetRow(0U, peer)].addr;
    }
    if (!AllocAndCopyEidTable(tables)) {
        return false;
    }
    if (!BuildAndCopyUrmaInfoTable(tables)) {
        return false;
    }
    return true;
}

inline bool UrmaWorkspaceExtract::BuildSharedUrmaInfo()
{
    UrmaPeerInfoTables tables(0U, 0U);
    if (!channels_.ExtractSharedResources(tables.wqList, tables.cqList, tables.memList, tables.eidTable) ||
        tables.wqList.size() != CtxRowCount() || tables.cqList.size() != CtxRowCount() ||
        tables.memList.size() != TargetRowCount() || tables.eidTable.size() != TargetRowCount() * kUrmaEidBytes) {
        return false;
    }
    detail::WorkspaceLayout workspace{};
    if (detail::ComputeLayout(rankCount_, layout_, aivCount_, jettiesPerCore_, jettiesPerCore_, workspace, true) !=
            ACL_SUCCESS ||
        workspace.infoBytes != urmaInfoBytes_ || !PrepareSharedQueueTables(workspace, tables)) {
        return false;
    }
    peerBaseAddrs_.resize(rankCount_);
    for (uint32_t peer = 0U; peer < rankCount_; peer = peer + 1U) {
        peerBaseAddrs_[peer] = tables.memList[TargetRow(0U, peer)].addr;
    }
    if (!AllocAndCopyEidTable(tables) || !InitializeSharedJfcState(workspace)) {
        return false;
    }
    return BuildAndCopyUrmaInfoTable(tables);
}

inline bool UrmaWorkspaceExtract::PrepareSharedQueueTables(
    const detail::WorkspaceLayout& workspace, UrmaPeerInfoTables& tables)
{
    const uint32_t firstActiveQueueRow = IsPerPeer() && rankId_ == 0U ? rowsPerPeer_ : 0U;
    if (firstActiveQueueRow >= tables.cqList.size()) {
        return false;
    }
    // The shared resource owner validates SDK outputs before building these
    // tables. Extraction only copies them; bind the software progress here.
    const UrmaCqCtx urmaCqCtx = tables.cqList[firstActiveQueueRow];
    const uint64_t sharedJfcStateAddress =
        reinterpret_cast<uint64_t>(urmaInfoDevice_) + detail::GetSharedJfcStateOffset(workspace);
    const uint64_t sqTableAddress = reinterpret_cast<uint64_t>(urmaInfoDevice_) + kUrmaQueueMetadataOffset;
    for (uint32_t row = 0U; row < tables.wqList.size(); row = row + 1U) {
        auto& wq = tables.wqList[row];
        if (IsPerPeer() && row / rowsPerPeer_ == rankId_) {
            continue;
        }
        const uint64_t sqRowAddress = sqTableAddress + static_cast<uint64_t>(row) * sizeof(UrmaWQCtx);
        wq.headAddr = sqRowAddress + offsetof(UrmaWQCtx, bbProducer);
        wq.tailAddr = sqRowAddress + offsetof(UrmaWQCtx, completedBb);
        wq.bbProducer = 0U;
        wq.completedBb = 0U;
        wq.submittedWqeCount = 0U;
        wq.publishedNoCqePeer = 0U;
    }
    UrmaCqCtx sharedCq = urmaCqCtx;
    sharedCq.headAddr = sharedJfcStateAddress + offsetof(UrmaSharedJfcState, usedCqeNum);
    sharedCq.tailAddr = sharedJfcStateAddress + offsetof(UrmaSharedJfcState, consumer);
    sharedCq.completedCqe = 0U;
    for (auto& cq : tables.cqList) {
        cq = sharedCq;
    }
    return true;
}

inline bool UrmaWorkspaceExtract::InitializeSharedJfcState(const detail::WorkspaceLayout& workspace)
{
    const uint64_t sharedJfcStateOffset = detail::GetSharedJfcStateOffset(workspace);
    auto* destination = static_cast<uint8_t*>(urmaInfoDevice_) + sharedJfcStateOffset;
    UrmaSharedJfcState sharedJfcState{};
    sharedJfcState.infoAddress = reinterpret_cast<uint64_t>(urmaInfoDevice_);
    return aclrtMemcpy(
               destination, sizeof(sharedJfcState), &sharedJfcState, sizeof(sharedJfcState),
               ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
}

} // namespace urma
} // namespace comm
} // namespace pto

#endif // PTO_COMM_ASYNC_URMA_WORKSPACE_EXTRACT_IMPL_HPP
