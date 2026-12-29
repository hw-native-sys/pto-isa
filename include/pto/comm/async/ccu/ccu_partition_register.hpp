/**
Copyright (c) 2025 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef PTO_COMM_ASYNC_CCU_CCU_PARTITION_REGISTER_HPP
#define PTO_COMM_ASYNC_CCU_CCU_PARTITION_REGISTER_HPP

#include "pto/comm/async/ccu/ccu_register.hpp"

namespace pto::comm::ccu::detail {

// A partitioned inline entry keeps the original launch buffer order and a single
// AIV argument. Each physical mission owns its own gate, stream and completion.
template <bool Compact, size_t BufferCount, typename... Programs>
struct CcuPartitionedMission {
    static constexpr bool kSupportsQueue = false;
    static constexpr uint64_t kDecisionOffset = 64;
    using Parts = CcuRegisteredKernel<CcuCollectiveMission<Programs, HCCL_DATA_TYPE_FP16, true>...>;
    using Indices = std::index_sequence_for<Programs...>;

    static bool Supports(const CcuDevice& device, const CcuRegisterArgs& args)
    {
        return !args.useMappedXN && (CcuCollectiveMission<Programs>::Supports(device, args) && ...);
    }

    class Registered {
    public:
        static constexpr size_t kMissionCount = sizeof...(Programs);
        using LaunchArgs = std::conditional_t<Compact, CcuLaunchArgs<2>, CcuProgramLaunchArgs<BufferCount>>;

        Registered(Parts&& parts, uint64_t table) : parts_(std::move(parts)), table_(table) {}

        template <size_t I>
        const auto& Mission() const
        {
            return parts_.template Mission<I>();
        }

        bool UsesMsHandoff() const { return UsesMsHandoffImpl(Indices{}); }

        uint64_t PayloadCapacity() const { return Mission<0>().PayloadCapacity(); }

        CcuExecContext Context() const { return CcuExecContext{active_ ? table_ : 0}; }

        CcuResult Launch(const LaunchArgs& args)
        {
            if (failed_) {
                return CcuResult::CCU_E_INTERNAL;
            }
            if (active_) {
                return CcuResult::CCU_E_DRV_BUSY;
            }
            return LaunchImpl(args, Indices{});
        }

        aclError Synchronize(int32_t timeoutMs)
        {
            const auto status = SynchronizeImpl(timeoutMs, Indices{});
            if (status == ACL_SUCCESS) {
                active_ = false;
            }
            return status;
        }

    private:
        template <size_t... I>
        bool UsesMsHandoffImpl(std::index_sequence<I...>) const
        {
            return (Mission<I>().UsesMsHandoff() || ...);
        }

        template <typename Program>
        static auto LocalArgs(const LaunchArgs& args)
        {
            CcuProgramLaunchArgs<Program::kGlobalSlots.size()> local{};
            local.tokens = args.tokens;
            local.workItemCount = args.workItemCount;
            if constexpr (!Compact) {
                local.peerWindows = args.peerWindows;
            }
            for (size_t i = 0; i < local.buffers.size(); ++i) {
                const auto index = Program::kGlobalSlots[i];
                if constexpr (Compact) {
                    const CcuProgramBuffer slots[] = {
                        {args.buffers[0], args.inputBytes},
                        {args.buffers[2], args.outputBytes},
                        {args.buffers[1], args.scratchBytes}};
                    local.buffers[i] = slots[index];
                } else {
                    local.buffers[i] = args.buffers[index];
                }
            }
            return local;
        }

        // Distinct GM views can still overlap at launch. Only reordered pairs
        // with a write need this check. MS-only buffers may have no address.
        bool ValidReordering(const LaunchArgs& args) const
        {
            if constexpr (!Compact) {
                using First = std::tuple_element_t<0, std::tuple<Programs...>>;
                for (const auto& pair : First::kDisjointSlots) {
                    const auto& a = args.buffers[pair[0]];
                    const auto& b = args.buffers[pair[1]];
                    if (!a.bases || !b.bases || !a.bytes || !b.bytes) {
                        continue;
                    }
                    for (uint32_t rank = 0; rank < Mission<0>().rankSize_; ++rank) {
                        const auto x = a.bases[rank], y = b.bases[rank];
                        if (x <= y ? y - x < a.bytes : x - y < b.bytes) {
                            return false;
                        }
                    }
                }
            }
            return true;
        }

        bool Publish(uint64_t decision) const
        {
            return aclrtMemcpy(
                       reinterpret_cast<void*>(table_ + kDecisionOffset), sizeof(decision), &decision, sizeof(decision),
                       ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
        }

        template <size_t... I>
        CcuResult LaunchImpl(const LaunchArgs& args, std::index_sequence<I...>)
        {
            // Complete all validation, view/state uploads and indirect argument
            // packing before any stream can start waiting for the group decision.
            if (!ValidReordering(args)) {
                return CcuResult::CCU_E_PARA;
            }
            std::array<std::vector<uint64_t>, kMissionCount> packed;
            CcuResult result = CcuResult::CCU_SUCCESS;
            if (!(((result = parts_.template Mission<I>().PrepareLaunch(
                        LocalArgs<Programs>(args), packed[I], table_ + kDecisionOffset)) == CcuResult::CCU_SUCCESS) &&
                  ...)) {
                return result;
            }
            if (!Publish(kPartitionPending)) {
                return CcuResult::CCU_E_INTERNAL;
            }
            size_t started = 0;
            const auto start = [&](auto& part, const auto& args) {
                result = part.LaunchPrepared(args);
                if (result != CcuResult::CCU_SUCCESS) {
                    return false;
                }
                ++started;
                return true;
            };
            if ((start(parts_.template Mission<I>(), packed[I]) && ...) && Publish(kPartitionRun)) {
                active_ = true;
                return CcuResult::CCU_SUCCESS;
            }

            // A driver may report failure after enqueue. Drain the attempted
            // stream as well. Never expose this launch to an AIV or reuse it.
            failed_ = true;
            const size_t attempted = std::min(started + 1, kMissionCount);
            const bool cancelled = Publish(kPartitionCancel);
            const auto drain = [&](auto index) {
                if (index >= attempted) {
                    return;
                }
                auto& part = parts_.template Mission<decltype(index)::value>();
                constexpr int32_t timeoutMs = 5000;
                if (!cancelled || part.Synchronize(timeoutMs) != ACL_SUCCESS) {
                    const auto error = aclrtStreamAbort(part.stream_);
                    std::fprintf(
                        stderr, "[CCU partition] cancellation failed for mission %zu, stream abort returned %d\n",
                        static_cast<size_t>(index), static_cast<int>(error));
                    result = CcuResult::CCU_E_INTERNAL;
                }
            };
            (drain(std::integral_constant<size_t, I>{}), ...);
            return result == CcuResult::CCU_SUCCESS ? CcuResult::CCU_E_INTERNAL : result;
        }

        template <size_t... I>
        aclError SynchronizeImpl(int32_t timeoutMs, std::index_sequence<I...>)
        {
            const aclError results[] = {parts_.template Mission<I>().Synchronize(timeoutMs)...};
            for (auto result : results) {
                if (result != ACL_SUCCESS) {
                    return result;
                }
            }
            return ACL_SUCCESS;
        }

        Parts parts_;
        uint64_t table_;
        bool active_{false};
        bool failed_{false};
    };

    template <size_t... I>
    static bool UploadContexts(const Parts& parts, uint64_t table, std::index_sequence<I...>)
    {
        const uint64_t states[] = {parts.template Mission<I>().stateVA_...};
        return aclrtMemcpy(
                   reinterpret_cast<void*>(table), sizeof(states), states, sizeof(states), ACL_MEMCPY_HOST_TO_DEVICE) ==
               ACL_SUCCESS;
    }

    static std::optional<Registered> Register(CcuDevice& device, const CcuRegisterArgs& args)
    {
        auto parts = Parts::Create(device, args);
        uint64_t table = 0;
        static_assert(sizeof...(Programs) * sizeof(uint64_t) <= kDecisionOffset);
        if (!parts || !device.Alloc(kDecisionOffset + sizeof(uint64_t), table) ||
            !UploadContexts(*parts, table, Indices{})) {
            return std::nullopt;
        }
        return Registered(std::move(*parts), table);
    }
};

} // namespace pto::comm::ccu::detail

#endif // PTO_COMM_ASYNC_CCU_CCU_PARTITION_REGISTER_HPP
