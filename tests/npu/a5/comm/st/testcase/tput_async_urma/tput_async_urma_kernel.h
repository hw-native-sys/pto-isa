/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#pragma once

#include <cstddef>
#include <cstdint>

template <typename T, size_t count>
bool RunPutAsyncUrmaRootPut(int n_ranks, int n_devices, int first_rank_id, int first_device_id);

bool RunPutAsyncUrmaSharedCq(uint32_t aivCount, uint32_t jettiesPerCore);

template <typename T, size_t count, int nAiv, int jettiesPerCore>
bool RunPutAsyncUrmaPool(int n_ranks, int n_devices, int first_rank_id, int first_device_id);
bool RunPutAsyncUrmaPoolAutoAivCount(int n_ranks, int n_devices, int first_rank_id, int first_device_id);

// PER_PEER with an explicit AIV width: nAiv blocks, jettiesPerCore private
// queues each, on every peer.
template <typename T, size_t count, int nAiv, int jettiesPerCore>
bool RunPutAsyncUrmaPerPeer(int n_ranks, int n_devices, int first_rank_id, int first_device_id);

// Every rank puts to every peer at once, with the payload checked per sender.
template <typename T, size_t count>
bool RunPutAsyncUrmaAllToAll(int n_ranks, int n_devices, int first_rank_id, int first_device_id);
