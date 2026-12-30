/**
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/

#ifndef TPUSH_HPP
#define TPUSH_HPP

#include <type_traits>
#include <pto/common/arch_macro.hpp>
#include <pto/common/fifo.hpp>
#include <pto/common/fixpipe.hpp>
#include <pto/npu/a5/TStore.hpp>
#include <pto/common/arch_impl_switch.hpp>
#include <pto/npu/a5/TMov.hpp>
#include <pto/common/debug.h>

namespace pto {

template <
    uint8_t FlagID, uint8_t DirType, uint32_t SlotSize, uint32_t SlotNum, uint32_t LocalSlotNum = 2,
    bool IsNoSplit = false, bool EN_UNIT_FLAG = false,
    typename CtrlConfig =
        CtrlPipeConfig<CtrlMergeMode::OR, IsNoSplit ? VecCubeRatio::V1C1_VEC0 : VecCubeRatio::V2C1_VECS>,
    uint32_t SyncPeriod_ = 0>
struct TPipe {
    static constexpr bool is_v2c_ctrl = (DirType == Direction::DIR_V2C_CTRL);
    static constexpr bool is_c2v_ctrl = (DirType == Direction::DIR_C2V_CTRL);
    static constexpr bool is_ctrl_pipe = is_v2c_ctrl || is_c2v_ctrl;
    static constexpr uint8_t DIR_MASK = 0x7;
    static constexpr uint8_t DIR_TYPE = is_ctrl_pipe ? DirType : (DIR_MASK & DirType);
    static constexpr bool is_c2v_ub = (DIR_TYPE == Direction::DIR_C2V);      // 1
    static constexpr bool is_v2c_mat = (DIR_TYPE == Direction::DIR_V2C);     // 2
    static constexpr bool is_both = (DIR_TYPE == Direction::DIR_BOTH);       // 3
    static constexpr bool is_c2v_gm = (DIR_TYPE == Direction::DIR_C2V_GM);   // 5
    static constexpr bool is_v2c_gm = (DIR_TYPE == Direction::DIR_V2C_GM);   // 6
    static constexpr bool is_both_gm = (DIR_TYPE == Direction::DIR_BOTH_GM); // 7
    static_assert(!is_ctrl_pipe || SyncPeriod_ <= 1, "Control FIFOs use a fixed per-message credit period.");
    using FreeCredit = TPipeFreeCredit<SlotNum, SyncPeriod_>;
    static constexpr uint32_t SyncPeriod = is_ctrl_pipe ? 1 : FreeCredit::SyncPeriod;
    static constexpr uint8_t FlagIDPlusOne = FlagID + 1;
    static constexpr uint8_t FlagIDPlusTwo = FlagID + 2;
    static constexpr uint8_t FlagIDPlusThree = FlagID + 3;
    static constexpr bool is_c2v = is_c2v_gm || is_c2v_ub || is_c2v_ctrl;
    static constexpr bool is_v2c = is_v2c_gm || is_v2c_mat || is_v2c_ctrl;
    static_assert(
        is_c2v || is_v2c || is_both || is_both_gm, "Fix: TPipe only supports C2V or V2C or Both communication on A5.");
    static constexpr uint8_t VEC_CORE_ID_OFFSET = 16;
    static_assert(
        is_ctrl_pipe || FlagIDPlusOne <= MAX_SYC_ID,
        "Fix: With Both direction, FlagID + 1 must be <= MAX_SYC_ID due to hardware limit.");
    static_assert(!is_ctrl_pipe || SlotNum > 0, "Control FIFO depth must be positive.");
    static_assert(!is_ctrl_pipe || SlotSize >= sizeof(uint32_t), "Control FIFO SlotSize must hold a uint32_t payload.");
    static_assert(
        !is_ctrl_pipe || !CtrlConfig::EnableForward || FlagID <= MAX_SYC_ID,
        "Control FIFO forward flag ID exceeds the hardware limit.");
    static_assert(
        !is_ctrl_pipe || !CtrlConfig::EnableBackward || FlagID + 1 <= MAX_SYC_ID,
        "Control FIFO backward flag ID exceeds the hardware limit.");
    static_assert(
        !is_ctrl_pipe || CtrlConfig::AivRatio == VecCubeRatio::V1C1_VEC0 ||
            CtrlConfig::AivRatio == VecCubeRatio::V1C1_VEC1 || CtrlConfig::AivRatio == VecCubeRatio::V2C1_VECS,
        "Control FIFO requires a valid AIV selection.");
    static_assert(
        !is_ctrl_pipe || CtrlConfig::MergeMode == CtrlMergeMode::NONE || CtrlConfig::MergeMode == CtrlMergeMode::OR ||
            CtrlConfig::MergeMode == CtrlMergeMode::AND,
        "Control FIFO requires NONE, OR, or AND merge mode.");
    static_assert(
        !is_v2c_ctrl || CtrlConfig::MergeMode != CtrlMergeMode::NONE || CtrlConfig::AivRatio != VecCubeRatio::V2C1_VECS,
        "NONE control merge requires a single active AIV for V2C.");
#if defined(PTO_NPU_ARCH_A6)
    static_assert(
        !is_ctrl_pipe || CtrlConfig::AivRatio == VecCubeRatio::V1C1_VEC0, "A6 control FIFO requires AIV0 only.");
#endif
    static constexpr bool ActiveAIV0 = CtrlConfig::AivRatio != VecCubeRatio::V1C1_VEC1;
    static constexpr bool ActiveAIV1 = CtrlConfig::AivRatio != VecCubeRatio::V1C1_VEC0;
    // V2C reserves one word per producer; C2V broadcasts one shared word.
    static constexpr uint32_t CTRL_SLOT_BYTES = is_v2c_ctrl && ActiveAIV0 && ActiveAIV1 ? 8 : 4;
    static constexpr uint32_t FIFO_BYTES = (is_ctrl_pipe ? CTRL_SLOT_BYTES : SlotSize) * SlotNum;

    PTO_INTERNAL static bool activeVector()
    {
#ifdef PTO_COMPILE_VEC
        return get_subblockid() == 0 ? ActiveAIV0 : ActiveAIV1;
#else
        return false;
#endif
    }

    // AIC addresses each selected AIV flag lane; AIV uses its local flag ID.
    template <bool Set, uint8_t Flag>
    PTO_INTERNAL static void cubeFlags()
    {
#ifdef PTO_COMPILE_CUBE
        if constexpr (ActiveAIV0) {
            if constexpr (Set) {
                set_intra_block(PIPE_S, Flag);
            } else {
                wait_intra_block(PIPE_S, Flag);
            }
        }
        if constexpr (ActiveAIV1) {
            if constexpr (Set) {
                set_intra_block(PIPE_S, Flag + VEC_CORE_ID_OFFSET);
            } else {
                wait_intra_block(PIPE_S, Flag + VEC_CORE_ID_OFFSET);
            }
        }
#endif
    }

    struct DataProducerState {};
    struct ControlProducerState {
        uint32_t pushCount = 0;
        mutable uint32_t waitedCount = 0;
        PTO_INTERNAL ControlProducerState() = default;
        ControlProducerState(const ControlProducerState&) = delete;
        ControlProducerState& operator=(const ControlProducerState&) = delete;
    };

    // -------------------------------------------------------------------------
    // RingFiFo
    // -------------------------------------------------------------------------
    using RingFiFo = RingFIFO<is_ctrl_pipe ? CTRL_SLOT_BYTES : SlotSize, SlotNum, LocalSlotNum>;

    template <typename SlotTile>
    static constexpr bool isLocalSlot =
        (is_c2v_ub && SlotTile::Loc == TileType::Vec) || (is_v2c_mat && SlotTile::Loc == TileType::Mat);

    template <TileSplitAxis Split>
    PTO_INTERNAL static void checkLocalSlotSplit()
    {
        CheckSplitMode<Split>();
#if !defined(PTO_NPU_ARCH_A6) && !defined(PTO_NPU_ARCH_A6R2)
        static_assert(
            IsNoSplit == (Split == TileSplitAxis::TILE_NO_SPLIT),
            "Local slot split mode must match the TPipe IsNoSplit setting for credit drain.");
#endif
    }

    PTO_INTERNAL static bool shouldWaitFree(uint32_t tileIndex)
    {
        if constexpr (is_ctrl_pipe) {
            return CtrlConfig::EnableBackward;
        } else {
            return FreeCredit::shouldWaitFree(tileIndex);
        }
    }

    PTO_INTERNAL static bool shouldNotifyFree(uint32_t tileIndex)
    {
        if constexpr (is_ctrl_pipe) {
            return CtrlConfig::EnableBackward;
        } else {
            return FreeCredit::shouldNotifyFree(tileIndex);
        }
    }

    // -------------------------------------------------------------------------
    // Producer Interface
    // -------------------------------------------------------------------------
    struct Producer : std::conditional_t<is_ctrl_pipe, ControlProducerState, DataProducerState> {
        uint32_t subTileIndex = 0;
        uint32_t tileIndex = 0;
        bool isRecord = true;
        bool isAllocate = true;
        int entryOffset = 0;

        PTO_INTERNAL Producer() = default;

        PTO_INTERNAL void setTileId(int tIndex, int subIndex)
        {
            subTileIndex = subIndex;
            tileIndex = tIndex;
        }

        PTO_INTERNAL int getTileId() const { return tileIndex; }

        PTO_INTERNAL int getSubTileId() const { return subTileIndex; }

        PTO_INTERNAL void setAllocateStatus(bool allocate) { isAllocate = allocate; }

        PTO_INTERNAL bool getAllocateStatus() const { return isAllocate; }

        PTO_INTERNAL void setRecordStatus(bool record) { isRecord = record; }

        PTO_INTERNAL bool getRecordStatus() const { return isRecord; }

        PTO_INTERNAL void setEntryOffset(int offset) { entryOffset = offset; }

        template <pipe_t Pipe, TileSplitAxis Split>
        PTO_INTERNAL static void setIntraBlockBySplit(uint8_t flagId)
        {
            set_intra_block(Pipe, flagId);
            if constexpr (Split != TileSplitAxis::TILE_NO_SPLIT) {
                set_intra_block(Pipe, flagId + VEC_CORE_ID_OFFSET);
            }
        }

        template <pipe_t Pipe, TileSplitAxis Split>
        PTO_INTERNAL static void waitIntraBlockBySplit(uint8_t flagId)
        {
            wait_intra_block(Pipe, flagId);
            if constexpr (Split != TileSplitAxis::TILE_NO_SPLIT) {
                wait_intra_block(Pipe, flagId + VEC_CORE_ID_OFFSET);
            }
        }

        // Slot repositioning does not reset the count of outstanding releases.
        PTO_INTERNAL void waitCtrlFree() const
        {
            if constexpr (CtrlConfig::EnableBackward) {
                if constexpr (is_c2v_ctrl) {
#ifdef PTO_COMPILE_CUBE
                    cubeFlags<false, FlagID + 1>();
                    ++this->waitedCount;
#endif
                } else {
#ifdef PTO_COMPILE_VEC
                    if (activeVector()) {
                        wait_intra_block(PIPE_S, FlagID + 1);
                        ++this->waitedCount;
                    }
#endif
                }
            }
        }

        /**
         * alloc: Request space in FIFO
         * 1. (iter >= Depth): Startup protection. Don't check flags when buffer is empty.
         * 2. (iter % Period == 0): Sparse sync. Only check flag periodically.
         */
        template <TileSplitAxis Split = kDefaultSplitMode>
        PTO_INTERNAL void allocate() const
        {
            if constexpr (!is_ctrl_pipe) {
                CheckSplitMode<Split>();
            }
            if constexpr (is_ctrl_pipe) {
                if (this->pushCount >= SlotNum) {
                    waitCtrlFree();
                }
            } else if constexpr (is_c2v) {
#ifdef PTO_COMPILE_CUBE
                waitIntraBlockBySplit<PIPE_FIX, Split>(FlagIDPlusOne);
#endif
            } else if constexpr (is_v2c_gm || is_v2c_mat) { // is_v2c (both gm and mat)
#ifdef PTO_COMPILE_VEC
                wait_intra_block(PIPE_MTE3, FlagIDPlusOne);
#endif
            } else if constexpr (is_both) {
#ifdef PTO_COMPILE_CUBE
                waitIntraBlockBySplit<PIPE_FIX, Split>(FlagIDPlusOne);
#endif
#ifdef PTO_COMPILE_VEC
                static_assert(
                    FlagIDPlusThree <= MAX_SYC_ID,
                    "Fix: With Both direction, FlagID + 3 must be <= MAX_SYC_ID due to hardware limit.");
                wait_intra_block(PIPE_MTE3, FlagIDPlusThree);
#endif
            } else if constexpr (is_both_gm) {
#ifdef PTO_COMPILE_CUBE
                waitIntraBlockBySplit<PIPE_FIX, Split>(FlagIDPlusOne);
#endif
#ifdef PTO_COMPILE_VEC
                static_assert(
                    FlagIDPlusThree <= MAX_SYC_ID,
                    "Fix: With Both direction, FlagID + 3 must be <= MAX_SYC_ID due to hardware limit.");
                wait_intra_block(PIPE_MTE3, FlagIDPlusThree);
#endif
            }
        }

        // Forward dependency: record (producer) and wait (consumer)
        /**
         * record - Producer signals that data is ready
         * Called by the producer after completing the operation (TSTORE_C2GM or TSTORE_V2GM)
         */
        template <TileSplitAxis Split = kDefaultSplitMode>
        PTO_INTERNAL void record() const
        {
            if constexpr (!is_ctrl_pipe) {
                CheckSplitMode<Split>();
            }
            if constexpr (is_ctrl_pipe) {
                if constexpr (CtrlConfig::EnableForward) {
                    if constexpr (is_c2v_ctrl) {
                        cubeFlags<true, FlagID>();
                    } else {
#ifdef PTO_COMPILE_VEC
                        if (activeVector()) {
                            set_intra_block(PIPE_S, FlagID);
                        }
#endif
                    }
                }
            } else if constexpr (is_c2v) {
#ifdef PTO_COMPILE_CUBE
                setIntraBlockBySplit<PIPE_FIX, Split>(FlagID);
#endif
            } else if constexpr (is_v2c_gm || is_v2c_mat) {
                set_intra_block(PIPE_MTE3, FlagID);
            } else if constexpr (is_both) {
#ifdef PTO_COMPILE_CUBE
                setIntraBlockBySplit<PIPE_FIX, Split>(FlagID);
#endif
#ifdef PTO_COMPILE_VEC
                set_intra_block(PIPE_MTE3, FlagIDPlusTwo);
#endif
            } else if constexpr (is_both_gm) {
#ifdef PTO_COMPILE_VEC
                set_intra_block(PIPE_MTE3, FlagIDPlusTwo);
#endif
#ifdef PTO_COMPILE_CUBE
                setIntraBlockBySplit<PIPE_FIX, Split>(FlagID);
#endif
            }
        }

        template <typename TileProd, TileSplitAxis Split>
        PTO_INTERNAL void pushAcc2VecFiFo(RingFiFo& fifo, TileProd& tile)
        {
            static_assert(
                !EN_UNIT_FLAG || Split == TileSplitAxis::TILE_NO_SPLIT || Split == TileSplitAxis::TILE_UP_DOWN,
                "Unit-flag local C2V requires no split or an up-down split.");
            static_assert(
                Split == TileSplitAxis::TILE_NO_SPLIT || Split == TileSplitAxis::TILE_UP_DOWN ||
                    Split == TileSplitAxis::TILE_LEFT_RIGHT,
                "Fix: For C2V(L0C-> UB) on A5, TILE_UP_DOWN_ODD/TILE_LEFT_RIGHT_ODD split modes are not supported.");
            constexpr STPhase phase = EN_UNIT_FLAG ? STPhase::Final : STPhase::Unspecified;
            using T = typename TileProd::DType;
            constexpr int ProdM = TileProd::Rows;
            constexpr int ProdN = TileProd::Cols;
            constexpr uint32_t splitNum = 2;
            constexpr int ConsM = (Split == TileSplitAxis::TILE_UP_DOWN) ? (ProdM / splitNum) : ProdM;
            constexpr int ConsN = (Split == TileSplitAxis::TILE_LEFT_RIGHT) ? (ProdN / splitNum) : ProdN;
            int vRows = (Split == TileSplitAxis::TILE_UP_DOWN) ? (tile.GetValidRow() / splitNum) : tile.GetValidRow();
            int vCols =
                (Split == TileSplitAxis::TILE_LEFT_RIGHT) ? (tile.GetValidCol() / splitNum) : tile.GetValidCol();
            using TileCons = Tile<TileType::Vec, T, ConsM, ConsN, BLayout::RowMajor, -1, -1>;
            TileCons vecTile(vRows, vCols);
            uint64_t entryBase = (tileIndex % RingFiFo::SLOT_NUM) * RingFiFo::SLOT_SIZE; // ConsM * ConsN * sizeof(T);
            TASSIGN(vecTile, (uint64_t)(fifo.C2V_CONSUMER_BUF + entryBase + entryOffset));

            if constexpr (Split == TileSplitAxis::TILE_NO_SPLIT) {
                TMOV_IMPL<TileCons, TileProd, AccToVecMode::SingleModeVec0, ReluPreMode::NoRelu, phase>(vecTile, tile);
            } else if constexpr (Split == TileSplitAxis::TILE_UP_DOWN) {
                static_assert(
                    !EN_UNIT_FLAG || TileProd::ValidRow == ProdM,
                    "Unit-flag C2V up-down split requires static full height.");
                static_assert(
                    (ProdM % 2 == 0) && (sizeof(T) == 4),
                    "Fix: For C2V(L0C-> UB), only support up-down split with ProdM being multiple of 2 due "
                    "to hardware requirement.");
                PTO_ASSERT(
                    (tile.GetValidRow() % 2 == 0) && (sizeof(T) == 4),
                    "Fix: For C2V(L0C-> UB), up-down split requires tile.GetValidRow() to be a multiple of 2 "
                    "and sizeof(T) to be 4 bytes due to hardware requirements. "
                    "tile.GetValidRow()=%u, sizeof(T)=%u bytes.",
                    static_cast<unsigned>(tile.GetValidRow()), static_cast<unsigned>(sizeof(T)));
                TMOV_IMPL<TileCons, TileProd, AccToVecMode::DualModeSplitM, ReluPreMode::NoRelu, phase>(vecTile, tile);
            } else if constexpr (Split == TileSplitAxis::TILE_LEFT_RIGHT) {
                static_assert(
                    (ProdN % 32 == 0) && (sizeof(T) == 4),
                    "Fix: For C2V(L0C-> UB), only support left-right split with ProdN being multiple of 32 "
                    "due to hardware requirement.");
                PTO_ASSERT(
                    (tile.GetValidCol() % 32 == 0) && (sizeof(T) == 4),
                    "Fix: For C2V(L0C-> UB), only support left-right split with ProdN being multiple of 32 due "
                    "to hardware requirement. tile.GetValidCol()=%u, sizeof(T)=%u bytes.",
                    static_cast<unsigned>(tile.GetValidCol()), static_cast<unsigned>(sizeof(T)));
                TMOV_IMPL<TileCons, TileProd, AccToVecMode::DualModeSplitN>(vecTile, tile);
            }
        }

        template <typename TileProd, TileSplitAxis Split>
        PTO_INTERNAL void pushVec2MatFiFo(RingFiFo& fifo, TileProd& tile, int32_t subBlockId)
        {
            static_assert(
                Split == TileSplitAxis::TILE_NO_SPLIT || Split == TileSplitAxis::TILE_UP_DOWN ||
                    Split == TileSplitAxis::TILE_LEFT_RIGHT,
                "Fix: For V2C(UB-> L1) on A5, TILE_UP_DOWN_ODD/TILE_LEFT_RIGHT_ODD split modes are not supported.");
            using T = typename TileProd::DType;
            constexpr uint32_t splitNum = 2;
            constexpr int ConsM = (Split == TileSplitAxis::TILE_UP_DOWN) ? TileProd::Rows * splitNum : TileProd::Rows;
            constexpr int ConsN =
                (Split == TileSplitAxis::TILE_LEFT_RIGHT) ? TileProd::Cols * splitNum : TileProd::Cols;
            int vRows = (Split == TileSplitAxis::TILE_UP_DOWN) ? tile.GetValidRow() * splitNum : tile.GetValidRow();
            int vCols = (Split == TileSplitAxis::TILE_LEFT_RIGHT) ? tile.GetValidCol() * splitNum : tile.GetValidCol();
            using MatTile = Tile<TileType::Mat, T, ConsM, ConsN, BLayout::ColMajor, -1, -1>;
            MatTile matTile(vRows, vCols);
            uint64_t entryBase = (tileIndex % RingFiFo::SLOT_NUM) * RingFiFo::SLOT_SIZE; // ConsM * ConsN * sizeof(T);
            TASSIGN_IMPL(matTile, (uint64_t)(fifo.V2C_CONSUMER_BUF + entryBase + entryOffset));
            if constexpr (Split == TileSplitAxis::TILE_NO_SPLIT) {
                // single vector core
                TINSERT_IMPL(matTile, tile, static_cast<uint16_t>(0), static_cast<uint16_t>(0));
            } else if constexpr (Split == TileSplitAxis::TILE_UP_DOWN) {
                int rowIndex = tile.GetValidRow() * static_cast<size_t>(subBlockId);
                TINSERT_IMPL(matTile, tile, static_cast<uint16_t>(rowIndex), static_cast<uint16_t>(0));
            } else if constexpr (Split == TileSplitAxis::TILE_LEFT_RIGHT) {
                PTO_ASSERT(
                    tile.GetValidCol() * sizeof(T) % 32 == 0,
                    "Fix: For V2C(UB->L1), tile's valid column must be multiple of 32 bytes due to hardware "
                    "requirement.");
                uint32_t colIndex = tile.GetValidCol() * static_cast<size_t>(subBlockId);
                TINSERT_IMPL(matTile, tile, static_cast<uint16_t>(0), static_cast<uint16_t>(colIndex));
            }
        }

        template <typename TileProd>
        PTO_INTERNAL void pushAcc2GMFiFo(RingFiFo& fifo, TileProd& tile)
        {
            using T = typename TileProd::DType;
            int ValidC = tile.GetValidCol();
            int ValidR = tile.GetValidRow();
            using GlobalStride = pto::Stride<1, 1, 1, -1, 1>;
            using GlobalShape = pto::Shape<1, 1, 1, -1, -1>;
            using GlobalData = GlobalTensor<T, GlobalShape, GlobalStride>;
            size_t entryBase = (tileIndex % RingFiFo::SLOT_NUM) * RingFiFo::SLOT_SIZE;
            __gm__ T* addr = (__gm__ T*)((uint64_t)fifo.GM_SLOT_BUFFER + entryBase + entryOffset);
            GlobalData gmData(addr, GlobalShape(ValidR, ValidC), GlobalStride(ValidC));
            if constexpr (EN_UNIT_FLAG) {
                TSTORE_IMPL<TileProd, GlobalData, AtomicType::AtomicNone, STPhase::Final>(gmData, tile);
            } else { // disable unit flag
                TSTORE_IMPL(gmData, tile);
            }
        }

        template <typename TileProd, TileSplitAxis Split>
        PTO_INTERNAL void pushVec2GMFiFo(RingFiFo& fifo, TileProd& tile, int32_t subBlockId)
        {
            using T = typename TileProd::DType;
            constexpr int splitNum = 2;
            const int gmValidR = tile.GetValidRow();
            const int gmValidC = tile.GetValidCol();
            const int gmStrideR = (Split == TileSplitAxis::TILE_LEFT_RIGHT) ? gmValidC * splitNum : gmValidC;
            size_t entryBase = (tileIndex % RingFiFo::SLOT_NUM) * RingFiFo::SLOT_SIZE;
            size_t subAIVOffset = 0;
            if constexpr (Split == TileSplitAxis::TILE_NO_SPLIT) {
                subAIVOffset = 0;
            } else if constexpr (Split == TileSplitAxis::TILE_UP_DOWN) {
                subAIVOffset = subBlockId * gmValidR * gmValidC * sizeof(T);
            } else { // TILE_LEFT_RIGHT
                subAIVOffset = subBlockId * gmValidC * sizeof(T);
            }
            using GlobalShape = pto::Shape<1, 1, 1, -1, -1>;
            using GlobalStride = pto::Stride<1, 1, 1, -1, 1>;
            using GlobalData = GlobalTensor<T, GlobalShape, GlobalStride>;
            __gm__ T* addr = (__gm__ T*)((uint64_t)fifo.GM_SLOT_BUFFER + entryBase + subAIVOffset + entryOffset);
            GlobalData globalData(addr, GlobalShape(gmValidR, gmValidC), GlobalStride(gmStrideR));
            TSTORE_IMPL(globalData, tile);
        }

        template <typename TileProd, TileSplitAxis Split>
        PTO_INTERNAL void pushVec2FiFoByDir(RingFiFo& fifo, TileProd& tile, int32_t subBlockId)
        {
            if constexpr (is_v2c_mat || is_both) {
                pushVec2MatFiFo<TileProd, Split>(fifo, tile, subBlockId);
            } else if constexpr (is_v2c_gm) {
                pushVec2GMFiFo<TileProd, Split>(fifo, tile, subBlockId);
            }
        }

        template <typename TileProd>
        PTO_INTERNAL void pushCtrl(RingFiFo& fifo, TileProd& tile)
        {
            static_assert(
                TileProd::Loc == TileType::Ctrl || (is_v2c_ctrl && TileProd::Loc == TileType::Vec),
                "Control FIFO requires a Ctrl producer, or a uint32 Vec producer for V2C.");
            static_assert(
                std::is_same_v<typename TileProd::DType, uint32_t>, "Control FIFO payload type must be uint32_t.");
            const uint32_t base = is_c2v_ctrl ? fifo.C2V_CONSUMER_BUF : fifo.V2C_CONSUMER_BUF;
            uint64_t address = base + (tileIndex % SlotNum) * CTRL_SLOT_BYTES + entryOffset;
            if constexpr (is_c2v_ctrl) {
#ifdef PTO_COMPILE_CUBE
                *reinterpret_cast<volatile __ssbuf__ uint32_t*>(address) = static_cast<uint32_t>(tile.data());
                ++this->pushCount;
#endif
            } else {
#ifdef PTO_COMPILE_VEC
                if (activeVector()) {
                    if constexpr (ActiveAIV0 && ActiveAIV1) {
                        address += get_subblockid() * sizeof(uint32_t);
                    }
                    uint32_t value;
                    if constexpr (TileProd::Loc == TileType::Ctrl) {
                        value = static_cast<uint32_t>(tile.data());
                    } else {
                        // The caller completes vector writes before this scalar UB read.
                        value = *tile.data();
                    }
                    *reinterpret_cast<volatile __ssbuf__ uint32_t*>(address) = value;
                    ++this->pushCount;
                }
#endif
            }
        }

        // NoQuant with Split and NZ2ND, need to support NZ2NZ
        template <typename TileProd, TileSplitAxis Split>
        PTO_INTERNAL void push(RingFiFo& fifo, TileProd& tile, int32_t subBlockId)
        {
            if constexpr (!is_ctrl_pipe) {
                CheckSplitMode<Split>();
            }
            if constexpr (is_ctrl_pipe) {
                pushCtrl(fifo, tile);
            } else if constexpr (TileProd::Loc == TileType::Acc) {
                if constexpr (is_c2v_ub || is_both) {
                    pushAcc2VecFiFo<TileProd, Split>(fifo, tile);
                } else if constexpr (is_c2v_gm) {
                    pushAcc2GMFiFo<TileProd>(fifo, tile);
                }
            } else if constexpr (TileProd::Loc == TileType::Vec) {
                pushVec2FiFoByDir<TileProd, Split>(fifo, tile, subBlockId);
            }
        }

        //---------------------------fixpipe features support---------------------------
        template <typename TileProd, typename TConfig>
        using FixpipeConsType = FixpipeConsDType_t<TConfig::QuantPre, typename TileProd::DType>;

        template <typename TileProd, typename T, LayoutMode_t LayoutMode>
        using FixpipeVecTile = std::conditional_t<
            LayoutMode == LayoutMode_t::NZ2ND,
            Tile<TileType::Vec, T, TileProd::Rows, TileProd::Cols, BLayout::RowMajor, TileProd::Rows, TileProd::Cols>,
            std::conditional_t<
                LayoutMode == LayoutMode_t::NZ2DN,
                Tile<
                    TileType::Vec, T, TileProd::Rows, TileProd::Cols, BLayout::ColMajor, TileProd::Rows,
                    TileProd::Cols>,
                Tile<
                    TileType::Vec, T, TileProd::Rows, TileProd::Cols, BLayout::ColMajor, TileProd::Rows, TileProd::Cols,
                    SLayout::RowMajor>>>;

        template <typename TileProd, typename TConfig>
        using FixpipeGlobalData = GlobalTensor<
            FixpipeConsType<TileProd, TConfig>, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<1, 1, 1, -1, 1>,
            TConfig::LayoutMode>;

        template <typename TileProd, typename TConfig>
        PTO_INTERNAL void pushAcc2VecFiFo(RingFiFo& fifo, TileProd& tile)
        {
            using T = FixpipeConsType<TileProd, TConfig>;
            using TileCons = FixpipeVecTile<TileProd, T, TConfig::LayoutMode>;
            TileCons consTile;
            uint64_t entryBase = (tileIndex % RingFiFo::SLOT_NUM) * RingFiFo::SLOT_SIZE;
            TASSIGN(consTile, (uint64_t)(fifo.C2V_CONSUMER_BUF + entryBase + entryOffset));
            TMovCcToUb<
                TileCons, TileProd, (AccToVecMode) static_cast<uint8_t>(TConfig::SubBlockId), TConfig::QuantPre,
                TConfig::ReluMode, TConfig::Phase>(
                consTile.data(), tile.data(), tile.GetValidRow(), tile.GetValidCol());
        }

        template <typename TileProd, typename TConfig>
        PTO_INTERNAL void pushAcc2GMFiFo(RingFiFo& fifo, TileProd& tile)
        {
            using T = FixpipeConsType<TileProd, TConfig>;
            using GlobalData = FixpipeGlobalData<TileProd, TConfig>;
            using GlobalShape = pto::Shape<1, 1, 1, -1, -1>;
            using GlobalStride = pto::Stride<1, 1, 1, -1, 1>;
            size_t entryBase = (tileIndex % RingFiFo::SLOT_NUM) * RingFiFo::SLOT_SIZE;
            __gm__ T* addr = (__gm__ T*)((uint64_t)fifo.GM_SLOT_BUFFER + entryBase + entryOffset);
            GlobalData globalTensor(
                addr, GlobalShape(tile.GetValidRow(), tile.GetValidCol()), GlobalStride(tile.GetValidCol()));

            if constexpr (TConfig::AtomicT == AtomicType::AtomicAdd) {
                SetAtomicAdd<typename GlobalData::DType>();
            }
            TStoreAcc<GlobalData, TileProd, TConfig::QuantPre, TConfig::ReluMode, TConfig::Phase>(
                globalTensor.data(), tile.data(), globalTensor.GetShape(GlobalTensorDim::DIM_0),
                globalTensor.GetShape(GlobalTensorDim::DIM_1), globalTensor.GetShape(GlobalTensorDim::DIM_2),
                globalTensor.GetShape(GlobalTensorDim::DIM_3), globalTensor.GetShape(GlobalTensorDim::DIM_4),
                globalTensor.GetStride(GlobalTensorDim::DIM_0), globalTensor.GetStride(GlobalTensorDim::DIM_1),
                globalTensor.GetStride(GlobalTensorDim::DIM_2), globalTensor.GetStride(GlobalTensorDim::DIM_3),
                globalTensor.GetStride(GlobalTensorDim::DIM_4), tile.GetValidRow(), tile.GetValidCol());
            if constexpr (TConfig::AtomicT == AtomicType::AtomicAdd) {
                set_atomic_none();
            }
        }

        template <typename TileProd, typename TConfig>
        PTO_INTERNAL void pushAcc2FiFoByDir(RingFiFo& fifo, TileProd& tile)
        {
            if constexpr (is_c2v_ub || is_both) {
                pushAcc2VecFiFo<TileProd, TConfig>(fifo, tile);
            } else if constexpr (is_c2v_gm) {
                pushAcc2GMFiFo<TileProd, TConfig>(fifo, tile);
            }
        }

        // cast quant, scalar quant, vector quant, NZ2ND, NZ2DN, NZ2NZ
        template <typename TileProd, typename TConfig>
        PTO_INTERNAL void push(RingFiFo& fifo, TileProd& tile)
        {
            static_assert(
                TileProd::Loc == TileType::Acc,
                "Fix: the push interface with cast quant mode only support Acc tile type!");
            pushAcc2FiFoByDir<TileProd, TConfig>(fifo, tile);
        } // end of push
    };

    // -------------------------------------------------------------------------
    // Consumer Interface
    // -------------------------------------------------------------------------
    struct Consumer {
        uint32_t tileIndex = 0;
        // Deferred frees advance independently of the FIFO addressing cursor.
        uint32_t freeIndex = 0;
        uint32_t subTileIndex = 0;
        bool isWait = true;
        bool isFree = true;
        int entryOffset = 0;

        PTO_INTERNAL Consumer() = default;

        PTO_INTERNAL void setTileId(int tid, int sub_tid)
        {
            tileIndex = tid;
            freeIndex = tid;
            subTileIndex = sub_tid;
        }

        PTO_INTERNAL int getTileId() const { return tileIndex; }

        PTO_INTERNAL int getSubTileId() const { return subTileIndex; }

        PTO_INTERNAL void setWaitStatus(bool wait) { isWait = wait; }

        PTO_INTERNAL bool getWaitStatus() const { return isWait; }

        PTO_INTERNAL void setFreeStatus(bool free) { isFree = free; }

        PTO_INTERNAL bool getFreeStatus() const { return isFree; }

        PTO_INTERNAL void setEntryOffset(int offset) { entryOffset = offset; }

        template <pipe_t Pipe, TileSplitAxis Split>
        PTO_INTERNAL static void waitIntraBlockBySplit(uint8_t flagId)
        {
            wait_intra_block(Pipe, flagId);
            if constexpr (Split != TileSplitAxis::TILE_NO_SPLIT) {
                wait_intra_block(Pipe, flagId + VEC_CORE_ID_OFFSET);
            }
        }

        template <pipe_t Pipe, TileSplitAxis Split>
        PTO_INTERNAL static void setIntraBlockBySplit(uint8_t flagId)
        {
            set_intra_block(Pipe, flagId);
            if constexpr (Split != TileSplitAxis::TILE_NO_SPLIT) {
                set_intra_block(Pipe, flagId + VEC_CORE_ID_OFFSET);
            }
        }

        PTO_INTERNAL void waitCtrl() const
        {
            if constexpr (CtrlConfig::EnableForward) {
                if constexpr (is_c2v_ctrl) {
#ifdef PTO_COMPILE_VEC
                    if (activeVector()) {
                        wait_intra_block(PIPE_S, FlagID);
                    }
#endif
                } else {
                    cubeFlags<false, FlagID>();
                }
            }
        }

        PTO_INTERNAL void freeCtrl() const
        {
            if constexpr (CtrlConfig::EnableBackward) {
                if constexpr (is_c2v_ctrl) {
#ifdef PTO_COMPILE_VEC
                    if (activeVector()) {
                        set_intra_block(PIPE_S, FlagID + 1);
                    }
#endif
                } else {
                    cubeFlags<true, FlagID + 1>();
                }
            }
        }

        template <typename TileCons>
        PTO_INTERNAL bool popCtrl(RingFiFo& fifo, TileCons& tile)
        {
            static_assert(TileCons::Loc == TileType::Ctrl, "Control FIFO requires a Ctrl consumer.");
            static_assert(
                std::is_same_v<typename TileCons::DType, uint32_t>, "Control FIFO payload type must be uint32_t.");
            const uint32_t base = is_c2v_ctrl ? fifo.C2V_CONSUMER_BUF : fifo.V2C_CONSUMER_BUF;
            const uint64_t address = base + (tileIndex % SlotNum) * CTRL_SLOT_BYTES + entryOffset;
            if constexpr (is_c2v_ctrl) {
#ifdef PTO_COMPILE_VEC
                if (activeVector()) {
                    tile.data() = *reinterpret_cast<volatile __ssbuf__ uint32_t*>(address);
                }
#endif
            } else {
#ifdef PTO_COMPILE_CUBE
                uint32_t value = *reinterpret_cast<volatile __ssbuf__ uint32_t*>(address);
                if constexpr (ActiveAIV0 && ActiveAIV1) {
                    const uint32_t other = *reinterpret_cast<volatile __ssbuf__ uint32_t*>(address + sizeof(uint32_t));
                    if constexpr (CtrlConfig::MergeMode == CtrlMergeMode::OR) {
                        value = (value != 0) || (other != 0);
                    } else {
                        value = (value != 0) && (other != 0);
                    }
                }
                if constexpr (CtrlConfig::MergeMode != CtrlMergeMode::NONE) {
                    value = value != 0;
                }
                tile.data() = value;
#endif
            }
            // Scalar consumers release each popped message with TFREE.
            return false;
        }

        /**
         * wait: Block until data is ready
         */
        template <TileSplitAxis Split = kDefaultSplitMode>
        PTO_INTERNAL void wait() const
        {
            if constexpr (!is_ctrl_pipe) {
                CheckSplitMode<Split>();
            }
            if constexpr (is_ctrl_pipe) {
                waitCtrl();
            } else if constexpr (is_c2v_gm) {
                wait_intra_block(PIPE_MTE2, FlagID);
            } else if constexpr (is_c2v_ub) {
#ifdef PTO_COMPILE_VEC
                wait_intra_block(PIPE_V, FlagID);
#endif
            } else if constexpr (is_v2c_gm) {
                waitIntraBlockBySplit<PIPE_MTE2, Split>(FlagID);
            } else if constexpr (is_v2c_mat) {
#ifdef PTO_COMPILE_CUBE
                waitIntraBlockBySplit<PIPE_MTE1, Split>(FlagID);
#endif
            } else if constexpr (is_both) {
#ifdef PTO_COMPILE_VEC // c2v_ub
                wait_intra_block(PIPE_V, FlagID);
#endif
#ifdef PTO_COMPILE_CUBE // v2c_mat
                waitIntraBlockBySplit<PIPE_MTE1, Split>(FlagIDPlusTwo);
#endif
            } else if constexpr (is_both_gm) {
#ifdef PTO_COMPILE_VEC
                wait_intra_block(PIPE_MTE2, FlagIDPlusOne);
#endif
#ifdef PTO_COMPILE_CUBE
                waitIntraBlockBySplit<PIPE_MTE2, Split>(FlagIDPlusTwo);
#endif
            }
        }

        /**
         * free: Release space in FIFO
         */
        template <TileSplitAxis Split = kDefaultSplitMode>
        PTO_INTERNAL void free() const
        {
            if constexpr (!is_ctrl_pipe) {
                CheckSplitMode<Split>();
            }
            if constexpr (is_ctrl_pipe) {
                freeCtrl();
            } else if constexpr (is_c2v_gm) {
#ifdef PTO_COMPILE_VEC
                set_intra_block(PIPE_MTE2, FlagIDPlusOne);
#endif
            } else if constexpr (is_c2v_ub) {
#ifdef PTO_COMPILE_VEC
                set_intra_block(PIPE_V, FlagIDPlusOne);
#endif
            } else if constexpr (is_both) {
#ifdef PTO_COMPILE_VEC
                set_intra_block(PIPE_V, FlagIDPlusOne);
#endif
#ifdef PTO_COMPILE_CUBE
                static_assert(
                    FlagIDPlusThree <= MAX_SYC_ID,
                    "Fix: With Both direction, FlagID + 3 must be <= MAX_SYC_ID due to hardware limit.");
                setIntraBlockBySplit<PIPE_MTE1, Split>(FlagIDPlusThree);
#endif
            } else if constexpr (is_v2c_gm || is_v2c_mat) {
#ifdef PTO_COMPILE_CUBE
                setIntraBlockBySplit<PIPE_MTE1, Split>(FlagIDPlusOne);
#endif
            } else if constexpr (is_both_gm) {
#ifdef PTO_COMPILE_VEC
                set_intra_block(PIPE_MTE2, FlagIDPlusOne);
#endif
#ifdef PTO_COMPILE_CUBE
                static_assert(
                    FlagIDPlusThree <= MAX_SYC_ID,
                    "Fix: With Both direction, FlagID + 3 must be <= MAX_SYC_ID due to hardware limit.");
                setIntraBlockBySplit<PIPE_MTE1, Split>(FlagIDPlusThree);
#endif
            }
        }

        template <typename TileCons, TileSplitAxis Split>
        PTO_INTERNAL void popTileFromVecFiFo(RingFiFo& fifo, TileCons& tile)
        {
            using T = typename TileCons::DType;
            uint32_t entryBase = (tileIndex % RingFiFo::SLOT_NUM) * RingFiFo::SLOT_SIZE;
            uint64_t localTileBase = fifo.C2V_CONSUMER_BUF + entryBase + entryOffset;
            TASSIGN_IMPL(tile, localTileBase);
        }

        template <typename TileCons, TileSplitAxis Split>
        PTO_INTERNAL void popTileFromMatFiFo(RingFiFo& fifo, TileCons& tile)
        {
            using T = typename TileCons::DType;
            uint32_t entryBase = (tileIndex % RingFiFo::SLOT_NUM) * RingFiFo::SLOT_SIZE;
            uint64_t localTileBase = fifo.V2C_CONSUMER_BUF + entryBase + entryOffset;
            TASSIGN_IMPL(tile, localTileBase);
        }

        template <typename TileCons, TileSplitAxis Split>
        PTO_INTERNAL void popVecTileFromGMFiFo(RingFiFo& fifo, TileCons& tile, int32_t subBlockId)
        {
            using T = typename TileCons::DType;
            size_t gmStrideR = tile.GetValidCol();
            constexpr int splitNum = 2;
            if constexpr (Split == TileSplitAxis::TILE_LEFT_RIGHT) {
                gmStrideR = splitNum * tile.GetValidCol();
            } else if constexpr (Split == TileSplitAxis::TILE_LEFT_RIGHT_ODD) {
                gmStrideR = splitNum * tile.GetValidCol() + 2 * subBlockId - 1;
            } else {
                gmStrideR = tile.GetValidCol();
            }
            // global tensor
            size_t subAIVOffset = 0;
            if constexpr (Split == TileSplitAxis::TILE_NO_SPLIT) {
                subAIVOffset = 0; // TILE_NO_SPLIT : single reader, no offset needed
            } else if constexpr (Split == TileSplitAxis::TILE_UP_DOWN) {
                subAIVOffset = subBlockId * tile.GetValidRow() * tile.GetValidCol() * sizeof(T);
            } else if constexpr (Split == TileSplitAxis::TILE_LEFT_RIGHT) {
                subAIVOffset = subBlockId * tile.GetValidCol() * sizeof(T);
            } else if constexpr (Split == TileSplitAxis::TILE_UP_DOWN_ODD) {
                subAIVOffset = subBlockId * (tile.GetValidRow() + subBlockId) * tile.GetValidCol() * sizeof(T);
            } else if constexpr (Split == TileSplitAxis::TILE_LEFT_RIGHT_ODD) {
                subAIVOffset = subBlockId * (tile.GetValidCol() + subBlockId) * sizeof(T);
            }
            size_t entryBase = (static_cast<size_t>(tileIndex) % RingFiFo::SLOT_NUM) * RingFiFo::SLOT_SIZE;
            __gm__ T* addr = (__gm__ T*)((uint64_t)fifo.GM_SLOT_BUFFER + entryBase + subAIVOffset + entryOffset);

            using GlobalStride = pto::Stride<1, 1, 1, -1, 1>;
            using GlobalShape = pto::Shape<1, 1, 1, -1, -1>;
            using GlobalData = GlobalTensor<T, GlobalShape, GlobalStride>;
            GlobalData globalData(addr, GlobalShape(tile.GetValidRow(), tile.GetValidCol()), GlobalStride(gmStrideR));

            // local vector tile
            uint64_t localTileBase =
                fifo.C2V_CONSUMER_BUF + (static_cast<size_t>(tileIndex) % RingFiFo::LOCAL_SLOT_NUM) * TileCons::Rows *
                                            TileCons::Cols * sizeof(T);
            TASSIGN_IMPL(tile, localTileBase);
            TLOAD_IMPL(tile, globalData);
        }

        template <typename TileCons, TileSplitAxis Split>
        PTO_INTERNAL void popMatTileFromGMFiFo(RingFiFo& fifo, TileCons& tile)
        {
            using T = typename TileCons::DType;
            size_t entryBase = (static_cast<size_t>(tileIndex) % RingFiFo::SLOT_NUM) * RingFiFo::SLOT_SIZE;
            __gm__ T* addr = (__gm__ T*)((uint64_t)fifo.GM_SLOT_BUFFER + entryBase + entryOffset);
            using GlobalStride = pto::Stride<1, 1, 1, -1, 1>;
            using GlobalShape = pto::Shape<1, 1, 1, -1, -1>;
            using GlobalData = GlobalTensor<T, GlobalShape, GlobalStride>;
            GlobalData globalT(
                addr, GlobalShape(tile.GetValidRow(), tile.GetValidCol()), GlobalStride(tile.GetValidCol()));

            uint64_t localTileBase =
                fifo.V2C_CONSUMER_BUF + (static_cast<size_t>(tileIndex) % RingFiFo::LOCAL_SLOT_NUM) * TileCons::Rows *
                                            TileCons::Cols * sizeof(T);
            TASSIGN_IMPL(tile, localTileBase);
            TLOAD_IMPL(tile, globalT);
        }

        template <typename TileCons, TileSplitAxis Split>
        PTO_INTERNAL bool pop(RingFiFo& fifo, TileCons& tile, int32_t subBlockId)
        {
            if constexpr (!is_ctrl_pipe) {
                CheckSplitMode<Split>();
            }
            if constexpr (is_ctrl_pipe) {
                return popCtrl(fifo, tile);
            } else {
                static_assert(
                    TileCons::Loc == TileType::Vec || TileCons::Loc == TileType::Mat,
                    "Fix: TPOP has unsupported tile type!");
                if constexpr (TileCons::Loc == TileType::Vec) {
                    if constexpr (is_c2v_ub || is_both) {
                        popTileFromVecFiFo<TileCons, Split>(fifo, tile);
                        return false;
                    } else if constexpr (is_c2v_gm) {
                        popVecTileFromGMFiFo<TileCons, Split>(fifo, tile, subBlockId);
                        return true;
                    }
                } else if constexpr (TileCons::Loc == TileType::Mat) {
                    if constexpr (is_v2c_mat || is_both) {
                        popTileFromMatFiFo<TileCons, Split>(fifo, tile);
                        return false;
                    } else if constexpr (is_v2c_gm) {
                        popMatTileFromGMFiFo<TileCons, Split>(fifo, tile);
                        return true;
                    }
                }
            }
        }
    };

    RingFiFo fifo;
    Producer prod;
    Consumer cons;

    // Shared post-ctor init used by the default ctor and any arch-injected extra ctors
    // (see PTO_TPIPE_EXTRA_CTORS_HEADER).
    PTO_INTERNAL void InitPipeAfterConstruct()
    {
        if constexpr (!is_ctrl_pipe && FreeCredit::kInitialFreeCredits > 0) {
            for (uint32_t credit = 0; credit < FreeCredit::kInitialFreeCredits; ++credit) {
                if constexpr (IsNoSplit) {
                    cons.template free<TileSplitAxis::TILE_NO_SPLIT>();
                } else {
                    cons.template free<TileSplitAxis::TILE_UP_DOWN>();
                }
            }
        }
    }

    // The first SlotNum pushes already occupy empty slots. FreeCredit::kInitialFreeCredits
    // is 0, including for split local pipes: SyncPeriod constructor credits would satisfy
    // the first wrap wait before the consumer retires that tile (issue 390).
    PTO_INTERNAL explicit TPipe(__gm__ void* GM_SLOT_BUFFER, uint32_t C2V_CONSUMER_BUF, uint32_t V2C_CONSUMER_BUF)
        : fifo(GM_SLOT_BUFFER, C2V_CONSUMER_BUF, V2C_CONSUMER_BUF), prod(), cons()
    {
        InitPipeAfterConstruct();
    }

    // Optional arch-specific TPipe constructors. Arch headers may define
    // PTO_TPIPE_EXTRA_CTORS_HEADER before including this file to inject extras.
#ifdef PTO_TPIPE_EXTRA_CTORS_HEADER
#include PTO_TPIPE_EXTRA_CTORS_HEADER
#endif

    // Drain credits the producer did not wait for. Split pipes wait on both flag lanes.
    PTO_INTERNAL ~TPipe()
    {
        if constexpr (is_ctrl_pipe) {
            if constexpr (CtrlConfig::EnableBackward) {
                const uint32_t pending = prod.pushCount - prod.waitedCount;
                for (uint32_t index = 0; index < pending; ++index) {
                    prod.waitCtrlFree();
                }
            }
        } else {
            const uint32_t drainCount = FreeCredit::countPendingFreeCredits(prod.tileIndex);
            ClearFreeSignal<IsNoSplit>(prod, drainCount);
        }
    }
};

template <typename Pipe, typename SlotTile, typename = void>
inline constexpr bool isLocalPipeSlot = false;

template <typename Pipe, typename SlotTile>
inline constexpr bool isLocalPipeSlot<Pipe, SlotTile, std::void_t<decltype(Pipe::template isLocalSlot<SlotTile>)>> =
    Pipe::template isLocalSlot<SlotTile>;

// An ordinary push reserves, writes, and publishes a slot. A view from TALLOC only needs publication.
template <typename Pipe, typename TileProd, TileSplitAxis Split, bool ExplicitSubBlock>
PTO_INTERNAL void pushTileToPipe(Pipe& pipe, TileProd& tile, int32_t subBlockId)
{
    if constexpr (isLocalPipeSlot<Pipe, TileProd>) {
        // TALLOC already waited for the slot and advanced the cursor.
        Pipe::template checkLocalSlotSplit<Split>();
        pipe.prod.template record<Split>();
    } else {
        if (pipe.prod.getAllocateStatus() && Pipe::shouldWaitFree(pipe.prod.tileIndex)) {
            pipe.prod.template allocate<Split>();
        }
        if constexpr (!ExplicitSubBlock && Split != TileSplitAxis::TILE_NO_SPLIT) {
            subBlockId = get_subblockid();
        }
        pipe.prod.template push<TileProd, Split>(pipe.fifo, tile, subBlockId);
        ++pipe.prod.tileIndex;
        if (pipe.prod.getRecordStatus()) {
            pipe.prod.template record<Split>();
        }
    }
}

template <typename Pipe, typename TileProd, TileSplitAxis Split>
PTO_INTERNAL void TPUSH_IMPL(Pipe& pipe, TileProd& tile, int32_t subBlockId)
{
    pushTileToPipe<Pipe, TileProd, Split, true>(pipe, tile, subBlockId);
}

template <typename Pipe, typename TileProd, TileSplitAxis Split, std::enable_if_t<is_tile_data_v<TileProd>, int> = 0>
PTO_INTERNAL void TPUSH_IMPL(Pipe& pipe, TileProd& tile)
{
    pushTileToPipe<Pipe, TileProd, Split, false>(pipe, tile, 0);
}

// TPUSH interface when push data from GM FIFO
template <
    typename Pipe, typename GlobalData, TileSplitAxis Split, std::enable_if_t<is_global_data_v<GlobalData>, int> = 0>
PTO_INTERNAL void TPUSH_IMPL(Pipe& pipe, GlobalData& gmTensor)
{
    (void)gmTensor;
    static_assert(
        Pipe::is_c2v_gm || Pipe::is_v2c_gm || Pipe::is_both_gm,
        "Fix: TPUSH with GlobalTensor is only supported by GM FIFO directions on A5.");
    pipe.prod.template record<Split>();
}

// TPUSH interface with quant(Noquant, cast, scalar, vector, scalar).
// MaxTrack (groupmax_en) is handled by A6R2's TPUSH_IMPL overload.
template <typename Pipe, typename TileProd, typename TConfig, std::enable_if_t<!TConfig::groupmax_en, int> = 0>
PTO_INTERNAL void TPUSH_IMPL(Pipe& pipe, TileProd& tile)
{
    bool isAllocate = pipe.prod.getAllocateStatus() && Pipe::shouldWaitFree(pipe.prod.tileIndex);
    if (isAllocate) {
        pipe.prod.template allocate<TileSplitAxis::TILE_NO_SPLIT>();
    }

    pipe.prod.template push<TileProd, TConfig>(pipe.fifo, tile);
    pipe.prod.tileIndex++;

    bool isRecord = pipe.prod.getRecordStatus();
    if (isRecord) {
        pipe.prod.template record<TileSplitAxis::TILE_NO_SPLIT>();
    }
}

//------------------------multiple pipe------------------------
template <
    uint8_t FlagID, FIFOType FiFoType, uint8_t FiFoDepth, uint8_t FiFoSyncT, typename TileDataProd,
    typename TileDataCons, bool EN_UNIT_FLAG = false, uint8_t LocalFiFoDepth = 2,
    VecCubeRatio VCRatio = VecCubeRatio::V2C1_VECS>
struct TMPipe {
    static constexpr uint8_t FlagIDPlusOne = FlagID + 1;
    static constexpr bool is_c2v_gm =
        (FiFoType == FIFOType::GM_FIFO) && (TileDataProd::Loc == TileType::Acc) && (TileDataCons::Loc == TileType::Vec);
    static constexpr bool is_c2v_ub = (FiFoType == FIFOType::VEC_FIFO) && (TileDataProd::Loc == TileType::Acc) &&
                                      (TileDataCons::Loc == TileType::Vec);
    static constexpr bool is_c2v = is_c2v_gm || is_c2v_ub;
    static constexpr bool is_v2c_gm =
        (FiFoType == FIFOType::GM_FIFO) && (TileDataProd::Loc == TileType::Vec) && (TileDataCons::Loc == TileType::Mat);
    static constexpr bool is_v2c_mat = (FiFoType == FIFOType::MAT_FIFO) && (TileDataProd::Loc == TileType::Vec) &&
                                       (TileDataCons::Loc == TileType::Mat);
    static constexpr bool is_v2c_ctrl = (FiFoType == FIFOType::CTRL_FIFO) && (TileDataProd::Loc == TileType::Vec) &&
                                        (TileDataCons::Loc == TileType::Ctrl);
    static constexpr bool is_v2c = is_v2c_gm || is_v2c_mat || is_v2c_ctrl;
    static_assert(
        is_c2v || is_v2c,
        "TPipe currently only supports Cube-to-Vec or Vec-to-Cube communication with specified tile and FIFO types.");
    static constexpr int VEC_CORE_ID_OFFSET = 16;
    static_assert(
        FlagIDPlusOne <= MAX_SYC_ID,
        "Fix: With single direction, FlagID + 1 must be <= MAX_SYC_ID due to hardware limit.");

    using DataFiFo = std::conditional_t<
        (FiFoType == FIFOType::GM_FIFO),
        DataFIFO<typename TileDataCons::DType, FiFoType, FiFoDepth, FiFoSyncT, LocalFiFoDepth>,
        DataFIFO<TileDataCons, FiFoType, FiFoDepth, FiFoSyncT>>;

    // -------------------------------------------------------------------------
    // Producer Interface
    // -------------------------------------------------------------------------
    struct Producer {
        int tile_id = 0;
        int sub_tile_id = 0;
        bool isAllocate = true;
        bool isRecord = true;
        int entryOffset = 0;

        PTO_INTERNAL Producer() = default;

        PTO_INTERNAL void setTileId(int t_id, int sub_t_id)
        {
            tile_id = t_id;
            sub_tile_id = sub_t_id;
        }

        PTO_INTERNAL int getTileId() const { return tile_id; }

        PTO_INTERNAL int getSubTileId() const { return sub_tile_id; }

        PTO_INTERNAL void setAllocateStatus(bool allocate) { isAllocate = allocate; }

        PTO_INTERNAL bool getAllocateStatus() const { return isAllocate; }

        PTO_INTERNAL void setRecordStatus(bool record) { isRecord = record; }

        PTO_INTERNAL bool getRecordStatus() const { return isRecord; }

        PTO_INTERNAL void setEntryOffset(int offset) { entryOffset = offset; }

        /**
         * alloc: Request space in FIFO
         * 1. (iter >= Depth): Startup protection. Don't check flags when buffer is empty.
         * 2. (iter % Period == 0): Sparse sync. Only check flag periodically.
         */
        PTO_INTERNAL void allocate() const
        {
            if constexpr (is_c2v) {
                // Cube producer waits for Vec consumer to free buffer
                // Vec signals on flag_id+1 only, but Cube must wait on BOTH
                // (because Vec0 signals flag_id+1, Vec1 signals flag_id+1+16 from Cube's view)
#ifdef PTO_COMPILE_CUBE
                wait_intra_block(PIPE_FIX, FlagIDPlusOne);
                wait_intra_block(PIPE_FIX, FlagIDPlusOne + VEC_CORE_ID_OFFSET);
#endif
            } else if constexpr (is_v2c_gm || is_v2c_mat) {
                // is_v2c (both gm and mat)
                // Vec producer waits for Cube consumer to free buffer
                // Cube signals on BOTH, Vec waits on flag_id+1 only
#ifdef PTO_COMPILE_VEC
                wait_intra_block(PIPE_MTE3, FlagIDPlusOne);
#endif
            } else if constexpr (is_v2c_ctrl) {
                // is_v2c_ctrl
                // Control signals from Vec to Cube: Vec signals on flag_id, Cube waits on flag_id only
#ifdef PTO_COMPILE_VEC
                wait_intra_block(PIPE_S, FlagIDPlusOne);
#endif
            }
        }

        // Forward dependency: record (producer) and wait (consumer)
        /**
         * record - Producer signals that data is ready
         * Called by the producer after completing the operation (TSTORE_C2GM or TSTORE_V2GM)
         */
        PTO_INTERNAL void record() const
        {
            if constexpr (is_c2v) {
#ifdef PTO_COMPILE_CUBE
                // Cube -> Vec: Cube sets BOTH flags on PIPE_FIX
                set_intra_block(PIPE_FIX, FlagID);
                set_intra_block(PIPE_FIX, FlagID + VEC_CORE_ID_OFFSET);
#endif
            } else if constexpr (is_v2c_gm || is_v2c_mat) { // is_v2c (both gm and mat)
                // Vec -> Cube: Vec sets flag_id only on PIPE_MTE3
                // Each Vec subblock executes this; hardware maps subblock 1's flag to flag_id+16
                set_intra_block(PIPE_MTE3, FlagID);
            } else { // is_v2c_ctrl
                // Control signals from Vec to Cube: Vec signals on flag_id, Cube waits on flag_id only
                set_intra_block(PIPE_S, FlagID);
            }
        }

        template <typename T, int ProdM, int ProdN, int ConsM, int ConsN>
        PTO_INTERNAL void pushAcc2GMFiFo(DataFiFo& fifo, TileDataProd& tile)
        {
            // calculate base address in GM FIFO for this tile
            constexpr int kTileFactor = ConsN / ProdN;
            uint32_t bufIndex = static_cast<uint32_t>(tile_id % DataFiFo::fifoDepth);
            size_t entryBase = bufIndex * kTileFactor * ProdM * ProdN * sizeof(T);
            using GlobalData = GlobalTensor<T, pto::Shape<1, 1, 1, ProdM, ProdN>, pto::Stride<1, 1, 1, ProdN, 1>>;
            GlobalData globalTensor((__gm__ T*)((uint64_t)fifo.fifoBase + entryBase + entryOffset));
            // store tile to GM FIFO, enable unit-flag or disable unit-flag
            if constexpr (EN_UNIT_FLAG) {
                TSTORE_IMPL<TileDataProd, GlobalData, AtomicType::AtomicNone, STPhase::Final>(globalTensor, tile);
            } else { // disable unit flag
                TSTORE_IMPL(globalTensor, tile);
            }
        }

        template <typename T, int ProdM, int ProdN, int ConsM, int ConsN, int VEC_CORES>
        PTO_INTERNAL void pushAcc2VecFiFo(DataFiFo& fifo, TileDataProd& tile)
        {
            static_assert(
                (TileDataProd::Loc == TileType::Acc) && (DataFiFo::fifoType == FIFOType::VEC_FIFO),
                "Fix: TPUSH has unsupported fifo type!");
            constexpr bool isSplitM = (ProdM != ConsM && ProdN == ConsN && VEC_CORES == 2);
            constexpr bool isSplitN = (ProdM == ConsM && ProdN != ConsN && VEC_CORES == 2);
            constexpr bool nonSplit = (ProdM == ConsM && ProdN == ConsN && VEC_CORES == 1);
            // Note: make sure the vecTile is stored in VEC_FIFO continuously.
            // dual vector cores(1c:2v)
            if constexpr (isSplitM) {
                // split M between two vectors
                constexpr int kTileFactor = ConsN / ProdN;
                constexpr uint32_t VecM = ProdM / VEC_CORES / kTileFactor;
                using TileDataVec = Tile<TileType::Vec, T, VecM, ProdN, BLayout::RowMajor, VecM, ProdN>;
                TileDataVec vecTile;
                uint64_t entryBase = (tile_id % DataFiFo::fifoDepth) * VecM * ProdN * sizeof(T);
                TASSIGN(vecTile, fifo.fifoBase + entryBase + entryOffset);
                TMOV_IMPL<TileDataVec, TileDataProd, AccToVecMode::DualModeSplitM>(vecTile, tile);
            } else if constexpr (isSplitN) {
                // split N between two vectors
                constexpr int kTileFactor = ConsN / ProdN;
                constexpr uint32_t VecN = ProdN / VEC_CORES / kTileFactor;
                using TileDataVec = Tile<TileType::Vec, T, ProdM, VecN, BLayout::RowMajor, ProdM, VecN>;
                TileDataVec vecTile;
                uint64_t entryBase = (tile_id % DataFiFo::fifoDepth) * ProdM * VecN * sizeof(T);
                TASSIGN(vecTile, fifo.fifoBase + entryBase + entryOffset);
                TMOV_IMPL<TileDataVec, TileDataProd, AccToVecMode::DualModeSplitN>(vecTile, tile);
            } else if constexpr (nonSplit) {
                // single vector core (1v:1v)
                TileDataCons vecTile;
                uint64_t entryBase = (tile_id % DataFiFo::fifoDepth) * ProdM * ProdN * sizeof(T);
                TASSIGN(vecTile, fifo.fifoBase + entryBase + entryOffset);
                TMOV_IMPL<TileDataCons, TileDataProd, AccToVecMode::SingleModeVec0>(vecTile, tile);
            } else {
                static_assert(
                    isSplitM || isSplitN || nonSplit, "Fix: TPUSH(pushAcc2VecFiFo) has unsupported split mode!");
            }
        }

        template <typename T, int ProdM, int ProdN, int ConsM, int ConsN>
        PTO_INTERNAL void pushVec2GMFiFo(DataFiFo& fifo, TileDataProd& tile)
        {
            static_assert(DataFiFo::fifoType == FIFOType::GM_FIFO, "Fix: TPUSH: unsupported fifoType!");
            // calculate base address in GM FIFO for this tile
            constexpr int kTileFactor = ProdN / ConsN;
            uint32_t bufIndex = static_cast<uint32_t>(tile_id % DataFiFo::fifoDepth);
            size_t entryBase = bufIndex * kTileFactor * ConsM * ConsN * sizeof(T);
            using GlobalDataSub = GlobalTensor<T, pto::Shape<1, 1, 1, ProdM, ConsN>, pto::Stride<1, 1, 1, ConsN, 1>>;
            using TileDataSub = Tile<TileType::Vec, T, ProdM, ProdN, BLayout::RowMajor, ProdM, ConsN>;
            TileDataSub subTile;
            __gm__ T* addr = (__gm__ T*)((uint64_t)fifo.fifoBase + entryBase + entryOffset);
            // store tile to GM FIFO in sub-tiles if needed (when Tile_S1 > Cube_S1)
            for (int sub_col = 0; sub_col < kTileFactor; ++sub_col) {
                __gm__ T* addrSub = addr + sub_col * ConsM * ConsN;
                GlobalDataSub globalDataSub((__gm__ T*)(addrSub));
                uint64_t col_byte_offset = static_cast<uint64_t>(sub_col * ConsN * sizeof(T));
                TASSIGN_IMPL(subTile, (uint64_t)tile.data() + col_byte_offset);
                TSTORE_IMPL(globalDataSub, subTile);
            }
        }

        template <typename T, int ProdM, int ProdN, int ConsM, int ConsN, int VEC_CORES>
        PTO_INTERNAL void pushVec2MatFiFo(DataFiFo& fifo, TileDataProd& tile)
        {
            static_assert(
                (TileDataProd::Loc == TileType::Vec) && (DataFiFo::fifoType == FIFOType::MAT_FIFO),
                "Fix: TPUSH has unsupported fifo type!");
            constexpr bool isSplitM = (ProdM != ConsM && ProdN == ConsN && VEC_CORES == 2);
            constexpr bool isSplitN = (ProdM == ConsM && ProdN != ConsN && VEC_CORES == 2);
            constexpr bool nonSplit = (ProdM == ConsM && ProdN == ConsN && VEC_CORES == 1);
            // dual vector cores
            if constexpr (isSplitM) {
                // split M between vectors
                constexpr uint32_t VecM = ConsM / VEC_CORES;
                int subblock_base_rows = VecM * static_cast<size_t>(get_subblockid());
                int row_offset = subblock_base_rows + entryOffset;
                uint64_t entryBase = (tile_id % DataFiFo::fifoDepth) * ConsM * ConsN * sizeof(T);
                TileDataCons matTile;
                TASSIGN_IMPL(matTile, fifo.fifoBase + entryBase);
                TINSERT_IMPL(matTile, tile, static_cast<uint16_t>(row_offset), static_cast<uint16_t>(0));
            } else if constexpr (isSplitN) {
                // split N between vectors
                int col_index = ProdN;
                uint64_t entryBase = (tile_id % DataFiFo::fifoDepth) * ConsM * ConsN * sizeof(T);
                TileDataCons matTile;
                TASSIGN_IMPL(matTile, fifo.fifoBase + entryBase);
                TINSERT_IMPL(matTile, tile, static_cast<uint16_t>(0), static_cast<uint16_t>(col_index));
            } else if constexpr (nonSplit) {
                // single vector core
                TileDataCons matTile;
                uint64_t entryBase = (tile_id % DataFiFo::fifoDepth) * ConsM * ConsN * sizeof(T);
                TASSIGN_IMPL(matTile, fifo.fifoBase + entryBase);
                TINSERT_IMPL(matTile, tile, static_cast<uint16_t>(0), static_cast<uint16_t>(0));
            } else {
                static_assert(
                    isSplitM || isSplitN || nonSplit, "Fix: TPUSH(pushVec2MatFiFo) has unsupported split mode!");
            }
        }

        template <typename T, int ProdM, int ProdN, int ConsM, int ConsN>
        PTO_INTERNAL void pushVec2CtrlFiFo(DataFiFo& fifo, TileDataProd& tile)
        {
            static_assert(
                DataFiFo::fifoType == FIFOType::CTRL_FIFO, "Fix: TPUSH(pushVec2CtrlFiFo) has unsupported fifoType!");
            uint32_t bufIndex = static_cast<uint32_t>(tile_id % DataFiFo::fifoDepth);
            uint64_t entryBase = bufIndex * sizeof(uint32_t);
            __ssbuf__ uint32_t* ctrlBuf = (__ssbuf__ uint32_t*)(fifo.fifoBase + entryBase + entryOffset);
            uint32_t ctrlSignal = *(tile.data());
            *(ctrlBuf) = ctrlSignal;
        }

        PTO_INTERNAL void push(DataFiFo& fifo, TileDataProd& tile)
        {
            // get tile shape and valid shape
            using T = typename TileDataProd::DType;
            constexpr int ProdM = TileDataProd::Rows;
            constexpr int ProdN = TileDataProd::Cols;
            constexpr int ConsM = TileDataCons::Rows;
            constexpr int ConsN = TileDataCons::Cols;
            constexpr int VEC_CORES = (VCRatio == VecCubeRatio::V2C1_VECS) ? 2 : 1;

            static_assert(
                TileDataProd::Loc == TileType::Acc || TileDataProd::Loc == TileType::Vec,
                "Fix: TPUSH has unsupported tile type!");
            if constexpr (TileDataProd::Loc == TileType::Acc) {
                static_assert(
                    (DataFiFo::fifoType == FIFOType::GM_FIFO) || (DataFiFo::fifoType == FIFOType::VEC_FIFO),
                    "Fix: TPUSH has unsupported fifo type!");
                if constexpr (DataFiFo::fifoType == FIFOType::GM_FIFO) {
                    pushAcc2GMFiFo<T, ProdM, ProdN, ConsM, ConsN>(fifo, tile);
                } else if constexpr (DataFiFo::fifoType == FIFOType::VEC_FIFO) {
                    pushAcc2VecFiFo<T, ProdM, ProdN, ConsM, ConsN, VEC_CORES>(fifo, tile);
                }
            } else if constexpr (TileDataProd::Loc == TileType::Vec) {
                static_assert(
                    DataFiFo::fifoType == FIFOType::GM_FIFO || DataFiFo::fifoType == FIFOType::MAT_FIFO ||
                        DataFiFo::fifoType == FIFOType::CTRL_FIFO,
                    "Fix: TPUSH has unsupported fifo type!");
                if constexpr (DataFiFo::fifoType == FIFOType::GM_FIFO) {
                    pushVec2GMFiFo<T, ProdM, ProdN, ConsM, ConsN>(fifo, tile);
                } else if constexpr (DataFiFo::fifoType == FIFOType::MAT_FIFO) {
                    pushVec2MatFiFo<T, ProdM, ProdN, ConsM, ConsN, VEC_CORES>(fifo, tile);
                } else if constexpr (DataFiFo::fifoType == FIFOType::CTRL_FIFO) {
                    pushVec2CtrlFiFo<T, ProdM, ProdN, ConsM, ConsN>(fifo, tile);
                }
            } // end of store
        }
    };

    // -------------------------------------------------------------------------
    // Consumer Interface
    // -------------------------------------------------------------------------
    struct Consumer {
        int tile_id = 0;
        int sub_tile_id = 0;
        bool isWait = true;
        bool isFree = true;
        int entryOffset = 0;

        PTO_INTERNAL Consumer() = default;

        PTO_INTERNAL void setTileId(int tid, int sub_tid)
        {
            tile_id = tid;
            sub_tile_id = sub_tid;
        }

        PTO_INTERNAL int getTileId() const { return tile_id; }

        PTO_INTERNAL int getSubTileId() const { return sub_tile_id; }

        PTO_INTERNAL void setWaitStatus(bool wait) { isWait = wait; }

        PTO_INTERNAL bool getWaitStatus() const { return isWait; }

        PTO_INTERNAL void setFreeStatus(bool free) { isFree = free; }

        PTO_INTERNAL bool getFreeStatus() const { return isFree; }

        PTO_INTERNAL void setEntryOffset(int offset) { entryOffset = offset; }

        /**
         * wait: Block until data is ready
         * Consumers strictly wait for data (no sparse optimization for safety).
         */
        PTO_INTERNAL void wait() const
        {
            if constexpr (is_c2v_gm) {
                // Cube -> Vec (GM path): Vec waits on PIPE_MTE2 (data loaded from GM)
                wait_intra_block(PIPE_MTE2, FlagID);
            } else if constexpr (is_c2v_ub) {
                // Cube -> Vec (UB path): Vec waits on PIPE_V before vector ops on UB data
                // Cube sets PIPE_FIX, Vec waits PIPE_V (Vec does vector ops, not TLOAD)
#ifdef PTO_COMPILE_VEC
                wait_intra_block(PIPE_V, FlagID);
#endif
            } else if constexpr (is_v2c_gm) {
                // Vec -> Cube (GM path): Cube waits on PIPE_MTE2, BOTH flags
                wait_intra_block(PIPE_MTE2, FlagID);
                wait_intra_block(PIPE_MTE2, FlagID + VEC_CORE_ID_OFFSET);
            } else if constexpr (is_v2c_mat) { // is_v2c_mat
                                               // Vec -> Cube (UB path - TINSERT): Cube waits on PIPE_MTE1, BOTH flags
#ifdef PTO_COMPILE_CUBE
                wait_intra_block(PIPE_MTE1, FlagID);
                wait_intra_block(PIPE_MTE1, FlagID + VEC_CORE_ID_OFFSET);
#endif
            } else { // is_v2c_ctrl
                wait_intra_block(PIPE_S, FlagID);
                wait_intra_block(PIPE_S, FlagID + VEC_CORE_ID_OFFSET);
            }
        }

        /**
         * free: Release space in FIFO
         * 1. (iter >= Depth - Period): Silence at start. Don't signal if Producer
         * is still enjoying the initial free buffer space.
         * 2. (is_sync_step): Accumulate free slots and signal in batches.
         */
        PTO_INTERNAL void free() const
        {
            if constexpr (is_c2v_gm) {
                // Vec consumer frees buffer for Cube - signals on PIPE_MTE2, flag_id+1 only
#ifdef PTO_COMPILE_VEC
                uint8_t freeCubeID = FlagIDPlusOne;
                set_intra_block(PIPE_MTE2, freeCubeID);
#endif
            } else if constexpr (is_c2v_ub) {
                // Vec consumer frees buffer for Cube - signals on PIPE_V, flag_id+1 only
                // Vec signals after vector ops complete (PIPE_V)
#ifdef PTO_COMPILE_VEC
                uint8_t freeCubeID = FlagIDPlusOne;
                set_intra_block(PIPE_V, freeCubeID);
#endif
            } else if constexpr (is_v2c_gm || is_v2c_mat) { // is_v2c (both gm and mat)
                // Cube consumer frees buffer for Vec - signals BOTH flags on PIPE_MTE1
#ifdef PTO_COMPILE_CUBE
                uint8_t freeVec0ID = FlagIDPlusOne;
                uint8_t freeVec1ID = FlagIDPlusOne + VEC_CORE_ID_OFFSET;
                set_intra_block(PIPE_MTE1, freeVec0ID);
                set_intra_block(PIPE_MTE1, freeVec1ID);
#endif
            } else { // is_v2c_ctrl
                     // Control signals from Vec to Cube: Vec signals on flag_id, Cube waits on flag_id only
#ifdef PTO_COMPILE_CUBE
                uint8_t freeVec0ID = FlagIDPlusOne;
                uint8_t freeVec1ID = FlagIDPlusOne + VEC_CORE_ID_OFFSET;
                set_intra_block(PIPE_S, freeVec0ID);
                set_intra_block(PIPE_S, freeVec1ID);
#endif
            }
        }

        template <typename T, int ProdM, int ProdN, int ConsM, int ConsN>
        PTO_INTERNAL void popVecTileFromGMFiFo(DataFiFo& fifo, TileDataCons& tile)
        {
            size_t bufIndex = static_cast<size_t>(tile_id) % fifo.fifoDepth;
            constexpr int kTileFactor = ConsN / ProdN;
            size_t entryBase = static_cast<size_t>(bufIndex) * kTileFactor * ProdM * ProdN * sizeof(T);
            __gm__ T* addr = (__gm__ T*)((uint64_t)fifo.fifoBase + entryBase + entryOffset);

            if constexpr (DataFiFo::useLocalFiFo) {
                uint64_t localTileBase =
                    (uint64_t)fifo.localFiFoBase +
                    (static_cast<size_t>(tile_id) % fifo.localFiFoDepth) * ConsM * ConsN * sizeof(T);
                TASSIGN_IMPL(tile, localTileBase);
            }

            using GlobalDataSub = GlobalTensor<T, pto::Shape<1, 1, 1, ConsM, ProdN>, pto::Stride<1, 1, 1, ProdN, 1>>;
            using TileDataSub = Tile<TileType::Vec, T, ConsM, ConsN, BLayout::RowMajor, ConsM, ProdN>;
            TileDataSub tileSub;
            for (int sub_col = 0; sub_col < kTileFactor; ++sub_col) {
                __gm__ T* addrSub = addr + sub_col * ProdM * ProdN;
                uint64_t col_byte_offset = sub_col * ProdN * sizeof(T);
                GlobalDataSub globalTensorSub(addrSub);
                TASSIGN_IMPL(tileSub, (uint64_t)tile.data() + col_byte_offset);
                TLOAD_IMPL(tileSub, globalTensorSub);
            }
        }

        template <typename T, int ProdM, int ProdN, int ConsM, int ConsN>
        PTO_INTERNAL void popTileFromLocalFiFo(DataFiFo& fifo, TileDataCons& tile)
        {
            uint32_t bufIndex = static_cast<uint32_t>(tile_id % DataFiFo::fifoDepth);
            size_t entryBase = bufIndex * ConsM * ConsN * sizeof(T);
            uint64_t localTileBase = fifo.fifoBase + entryBase + entryOffset;
            TASSIGN_IMPL(tile, localTileBase);
        }

        template <typename T, int ConsM, int ConsN, int ProdN>
        PTO_INTERNAL void popMatTileFromGMFiFo(DataFiFo& fifo, TileDataCons& tile)
        {
            uint32_t bufIndex = static_cast<uint32_t>(tile_id % fifo.fifoDepth);
            size_t entryBase = bufIndex * ConsM * ProdN * sizeof(T);
            using GlobalData = GlobalTensor<T, pto::Shape<1, 1, 1, ConsM, ConsN>, pto::Stride<1, 1, 1, ConsN, 1>>;
            GlobalData globalTensor((__gm__ T*)((uint64_t)fifo.fifoBase + entryBase + entryOffset));

            if constexpr (DataFiFo::useLocalFiFo) {
                uint64_t localTileBase =
                    (uint64_t)fifo.localFiFoBase +
                    (static_cast<size_t>(tile_id) % fifo.localFiFoDepth) * ConsM * ConsN * sizeof(T);
                TASSIGN_IMPL(tile, localTileBase);
            }
            TLOAD_IMPL(tile, globalTensor);
        }

        PTO_INTERNAL void popCtrlFromCtrlFiFo(DataFiFo& fifo)
        {
            uint32_t bufIndex = static_cast<uint32_t>(tile_id % fifo.fifoDepth);
            size_t entryBase = bufIndex * sizeof(uint32_t);
            uint64_t ctrlTileBase = fifo.fifoBase + entryBase + entryOffset;
            fifo.ctrlSignal = (*(__ssbuf__ uint32_t*)(ctrlTileBase) == 1) ? true : false;
        }

        PTO_INTERNAL bool pop(DataFiFo& fifo, TileDataCons& tile)
        {
            using T = typename TileDataCons::DType;
            constexpr int ProdM = TileDataProd::Rows;
            constexpr int ProdN = TileDataProd::Cols;
            constexpr int ConsM = TileDataCons::Rows;
            constexpr int ConsN = TileDataCons::Cols;
            constexpr int VEC_CORES = (VCRatio == VecCubeRatio::V2C1_VECS) ? 2 : 1;

            static_assert(
                TileDataCons::Loc == TileType::Vec || TileDataCons::Loc == TileType::Mat,
                "Fix: TPOP has unsupported tile type!");
            if constexpr (TileDataCons::Loc == TileType::Vec) {
                static_assert(
                    (DataFiFo::fifoType == FIFOType::GM_FIFO) || (DataFiFo::fifoType == FIFOType::VEC_FIFO),
                    "Fix: TPOP has unsupported fifo type!");
                if constexpr (DataFiFo::fifoType == FIFOType::GM_FIFO) {
                    popVecTileFromGMFiFo<T, ProdM, ProdN, ConsM, ConsN>(fifo, tile);
                    return true;
                } else if constexpr (DataFiFo::fifoType == FIFOType::VEC_FIFO) {
                    return false;
                } else if constexpr (DataFiFo::fifoType == FIFOType::CTRL_FIFO) {
                    popCtrlFromCtrlFiFo(fifo);
                    return false;
                }
            } else if constexpr (TileDataCons::Loc == TileType::Mat) {
                static_assert(
                    (DataFiFo::fifoType == FIFOType::GM_FIFO) || (DataFiFo::fifoType == FIFOType::MAT_FIFO),
                    "Fix: TPOP has unsupported fifo type!");
                if constexpr (DataFiFo::fifoType == FIFOType::GM_FIFO) {
                    popMatTileFromGMFiFo<T, ConsM, ConsN, ProdN>(fifo, tile);
                    return true;
                } else if constexpr (DataFiFo::fifoType == FIFOType::MAT_FIFO) {
                    return false;
                }
            }
        }
    };

    DataFiFo fifo;
    Producer prod;
    Consumer cons;

    // Constructors for GM_FIFO base address initialization
    template <FIFOType T = FiFoType, typename std::enable_if_t<T == FIFOType::GM_FIFO, int> = 0>
    PTO_INTERNAL explicit TMPipe(__gm__ typename TileDataCons::DType* gmFiFoBase, uint32_t localFiFoBase)
        : fifo(gmFiFoBase, localFiFoBase), prod(), cons()
    {
        cons.free();
    }

    template <FIFOType T = FiFoType, typename std::enable_if_t<T != FIFOType::GM_FIFO, int> = 0>
    PTO_INTERNAL explicit TMPipe(uint32_t fifoBase) : fifo(fifoBase), prod(), cons()
    {
        cons.free();
    }

    // Destructor for TPipe
    PTO_INTERNAL ~TMPipe() { prod.allocate(); }
};

template <typename TileData, typename Pipe>
PTO_INTERNAL void TPUSH_IMPL(TileData& tile, Pipe& pipe)
{
    // 1. Cross-Core: Wait for space
    bool isAllocate = pipe.prod.getAllocateStatus();
    if (isAllocate) {
        pipe.prod.allocate();
    }

    // 2. Address Calculation
    pipe.prod.push(pipe.fifo, tile);

    // 3； Cross-Core: Commit & Signal
    bool isRecord = pipe.prod.getRecordStatus();
    if (isRecord) {
        pipe.prod.record();
    }
}

} // namespace pto

#endif
