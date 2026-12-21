/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_MOE_EP_COMBINE_HANDLE_H_
#define PTO_MOE_EP_COMBINE_HANDLE_H_
#include "common/combine_layout.hpp"

struct CombineHandle {
    uint64_t recvWeights = 0;
    uint64_t metadata = 0;
    uint64_t rankOffsets = 0;
    uint64_t localRecvIndex = 0;
};
struct CombineKernelArgs {
    CombineConfig config{};
    CombineLayout layout{};
    CombineHandle handle{};
    uint64_t expertOutput = 0, topkIds = 0;
    uint64_t combinedX = 0, combinedWeights = 0;
    uint64_t symmetric = 0, urmaWorkspace = 0, completionAddr = 0;
};
extern "C" void LaunchMoeEpCombineIssue(CombineKernelArgs, void*);
extern "C" void LaunchMoeEpCombineEpilogue(CombineKernelArgs, void*);

#endif // PTO_MOE_EP_COMBINE_HANDLE_H_
