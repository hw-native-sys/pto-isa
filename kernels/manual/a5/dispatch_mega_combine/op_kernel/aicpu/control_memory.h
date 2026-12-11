/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef DISPATCH_MEGA_COMBINE_AICPU_CONTROL_MEMORY_H
#define DISPATCH_MEGA_COMBINE_AICPU_CONTROL_MEMORY_H

#include <stddef.h>
#include <stdint.h>

#include "common/aicpu_control_abi.h"

namespace mega_moe_aicpu {

// Order shared device-memory accesses across the DMA shareability domain.
// This includes Metadata's direct payload/Ready stores to peer HCCL windows;
// cross-server transport remains owned by URMA.
inline void AcquirePayload() { asm volatile("dmb oshld" ::: "memory"); }

template <typename T>
inline T LoadAcquire(const T* address)
{
    const T value = __atomic_load_n(address, __ATOMIC_RELAXED);
    AcquirePayload();
    return value;
}

inline void PublishPayload() { asm volatile("dmb oshst" ::: "memory"); }

template <typename T>
inline void StoreRelease(T* address, T value)
{
    PublishPayload();
    __atomic_store_n(address, value, __ATOMIC_RELEASE);
}

inline bool Cancelled(const MegaMoeAicpuControl& control, uint32_t generation)
{
    return LoadAcquire(&control.cancel) == generation;
}

inline void WaitHint() { asm volatile("yield" ::: "memory"); }

} // namespace mega_moe_aicpu

#endif // DISPATCH_MEGA_COMBINE_AICPU_CONTROL_MEMORY_H
