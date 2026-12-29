/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef LINX_SUPERNPUBENCH_BRIDGE_MULTI_THREAD_RES_CHECK_H_
#define LINX_SUPERNPUBENCH_BRIDGE_MULTI_THREAD_RES_CHECK_H_

#ifdef __CPU_SIM

#include <cstdint>
struct MultiThreadResCheckSync {};
inline void res_check_publish_inputs(MultiThreadResCheckSync&, std::uint32_t) { bench_ptoc::synchronize(); }
inline void res_check_wait_for_all(MultiThreadResCheckSync&, std::uint32_t) { bench_ptoc::synchronize(); }

#else
#include_next "multi_thread_res_check.h"
#endif

#endif // LINX_SUPERNPUBENCH_BRIDGE_MULTI_THREAD_RES_CHECK_H_
