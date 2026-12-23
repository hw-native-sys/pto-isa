/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the license.
*/

#ifndef PTO_COMM_ASYNC_COMMON_SDMA_CONSTANTS_HPP
#define PTO_COMM_ASYNC_COMMON_SDMA_CONSTANTS_HPP

#include <cstdint>
#include <type_traits>

namespace pto {
namespace comm {
namespace sdma {

namespace detail {

template <typename Attr, typename = void>
struct SdmaNpuArchAttribute {
    static constexpr Attr value = static_cast<Attr>(0);
};

template <typename Attr>
struct SdmaNpuArchAttribute<Attr, std::void_t<decltype(Attr::ACL_DEV_ATTR_NPU_ARCH)>> {
    static constexpr Attr value = Attr::ACL_DEV_ATTR_NPU_ARCH;
};

} // namespace detail

constexpr uint32_t kSdmaContextWorkspaceBytes = 16U * 1024U;
constexpr uint32_t kSdmaA5ContextWorkspaceBytes = 32U * 1024U;
// Context contains a 64-byte header and 256 bytes of metadata/staging/completion storage per channel.
constexpr uint32_t kSdmaLegacyContextChannelLimit = (kSdmaContextWorkspaceBytes - 64U) / 256U;
constexpr uint32_t kSdmaMaxChannelGroups = 48U;
constexpr uint32_t kSdmaA5MaxChannels = 72U;
constexpr uint32_t kSdmaMaxQueuesPerSession = 48U;
// SDMA pipeline synchronization accepts event IDs in [0, 7].
constexpr uint32_t kSdmaMaxSyncId = 7U;
constexpr uint32_t kSdmaTotalQueueNumOffset = sizeof(uint32_t);
constexpr uint32_t kSdmaFlagPayloadDepth = 64U;
constexpr uint32_t kSdmaPostIdFlagBytes = sizeof(uint64_t);
constexpr uint32_t kSdmaFlagPayloadBytesPerGroup = kSdmaFlagPayloadDepth * kSdmaPostIdFlagBytes;
constexpr uint32_t kSdmaSignalValueBytes = sizeof(int32_t);
constexpr uint32_t kSdmaSignalValueSlotsBytesPerGroup = kSdmaFlagPayloadDepth * kSdmaSignalValueBytes;
constexpr uint32_t kSdmaSignalValueSlotsBytes = kSdmaMaxChannelGroups * kSdmaSignalValueSlotsBytesPerGroup;
constexpr uint32_t kSdmaWorkspaceBytes =
    kSdmaContextWorkspaceBytes + kSdmaMaxChannelGroups * kSdmaFlagPayloadBytesPerGroup + kSdmaSignalValueSlotsBytes;

constexpr uint32_t kSdmaHostStreamInfoBytes = 64U;
constexpr uint32_t kSdmaOpResInfoBytes = 64U;
// Tensor regions include the legacy input[2] + reserved[6] and output + reserved[47] padding.
constexpr uint32_t kSdmaInputTensorRegionBytes = 8U * sizeof(uint64_t);
constexpr uint32_t kSdmaOutputTensorRegionBytes = 48U * sizeof(uint64_t);

// Preserve the legacy tensor padding and ACLNN scratch boundary for the 48-channel layout.
struct SdmaWorkspaceLayout {
    uint32_t channelCount;
    uint64_t workspaceBytes;
    uint64_t streamsOffset;
    uint64_t opResOffset;
    uint64_t inputOffset;
    uint64_t outputOffset;
    uint64_t scratchOffset;

    constexpr explicit SdmaWorkspaceLayout(uint32_t count)
        : channelCount(count),
          workspaceBytes(
              (count > kSdmaLegacyContextChannelLimit ? kSdmaA5ContextWorkspaceBytes : kSdmaContextWorkspaceBytes) +
              count * (kSdmaFlagPayloadBytesPerGroup + kSdmaSignalValueSlotsBytesPerGroup)),
          streamsOffset(workspaceBytes),
          opResOffset(streamsOffset + count * kSdmaHostStreamInfoBytes),
          inputOffset(opResOffset + kSdmaOpResInfoBytes),
          outputOffset(inputOffset + kSdmaInputTensorRegionBytes),
          scratchOffset(outputOffset + kSdmaOutputTensorRegionBytes)
    {}
};

} // namespace sdma
} // namespace comm
} // namespace pto

#endif // PTO_COMM_ASYNC_COMMON_SDMA_CONSTANTS_HPP
