/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_GQM_HPP_
#define PTO_GQM_HPP_

#if !defined(__CPU_SIM)
#if !defined(__linx_v5) || __linx_xlen != 64
#error "The native GQM API requires a 64-bit LinxV5 target"
#endif

#if !defined(__linx_gqm_pair)
#error "This TileOP revision requires the paired HL.Q ABI"
#endif
#endif

#include "pto_gqm_pair.hpp"

#endif // PTO_GQM_HPP_
