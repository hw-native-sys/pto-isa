/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_RDMA_WORKSPACE_CONFIG_HPP
#define PTO_COMM_ASYNC_RDMA_WORKSPACE_CONFIG_HPP

#include <cstdint>
#include <string>
#include <vector>

#include "pto/comm/rdma_backend.hpp"

namespace pto::comm::rdma {

struct WorkspaceConfig {
    std::string localIp;
    std::vector<std::string> peerIps;
    std::vector<uint32_t> peerPhyIds;
    std::vector<uint64_t> peerSymAddrs;
    void* symmetricAddr{nullptr};
    uint64_t symmetricSize{0};
    uint32_t rankId{0};
    uint32_t rankCount{0};
    uint32_t phyId{0};
    // Number of QPs per peer; all ranks must use the same value.
    uint32_t qpNum{1};
    uint16_t basePort{60032};
    uint8_t reserved[5]{0};
    RdmaCqConsumer cqConsumer{RdmaCqConsumer::AivSelf};
};

} // namespace pto::comm::rdma

#endif // PTO_COMM_ASYNC_RDMA_WORKSPACE_CONFIG_HPP
