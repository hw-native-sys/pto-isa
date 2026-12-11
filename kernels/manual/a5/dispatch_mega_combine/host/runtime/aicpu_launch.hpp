/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef DISPATCH_MEGA_COMBINE_AICPU_LAUNCH_HPP
#define DISPATCH_MEGA_COMBINE_AICPU_LAUNCH_HPP

#include "acl/acl.h"
#include "common/kernel_launch.hpp"
#include "common/aicpu_control_abi.h"

// Owned by one rank for the lifetime of its model buffers.
class MegaMoeAicpuLauncher {
public:
    MegaMoeAicpuLauncher() = default;
    ~MegaMoeAicpuLauncher();
    MegaMoeAicpuLauncher(const MegaMoeAicpuLauncher&) = delete;
    MegaMoeAicpuLauncher& operator=(const MegaMoeAicpuLauncher&) = delete;

    static void PrepareRuntimeEnvironment();

    void Initialize(aclrtStream compute);
    void LaunchAndJoin(const MegaMoeLaunchArgs& args, aclrtStream compute);

private:
    struct PinnedState {
        MegaMoeAicpuControl snapshot;
        alignas(64) uint32_t command;
    };

    void Publish(size_t offset);
    void WaitForAdmission();
    void CancelBeforeGo(aclrtStream compute, unsigned submitted);
    aclrtStream stageStream_ = nullptr;
    aclrtStream producerStream_ = nullptr;
    aclrtStream commandStream_ = nullptr;
    aclrtBinHandle binary_ = nullptr;
    aclrtFuncHandle stage_ = nullptr;
    aclrtFuncHandle producer_ = nullptr;
    MegaMoeAicpuControl* control_ = nullptr;
    PinnedState* host_ = nullptr;
    static constexpr int timeoutMs_ = 60000;
    uint32_t generation_ = 0;
};

#endif // DISPATCH_MEGA_COMBINE_AICPU_LAUNCH_HPP
