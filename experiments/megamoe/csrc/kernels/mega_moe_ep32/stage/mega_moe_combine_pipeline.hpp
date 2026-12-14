// Copyright (c) 2026, Lu Lu
#ifndef MEGA_MOE_COMBINE_PIPELINE_H
#define MEGA_MOE_COMBINE_PIPELINE_H

#include "kernels/mega_moe/stage/mega_moe_gmm2_combine.hpp"

namespace MegaMoeImpl {

// The metadata is consumed at issue. Only row bodies and their MTE3 credits survive a transition.
class CrossExpertCombinePipeline {
public:
    __aicore__ inline bool Enabled(const Params& params) const
    {
        return UseHierarchicalRoce(params.tilingData);
    }

    // The caller has acquired this slice's GMM2-ready counter. Ownership and
    // route metadata are identical to RunTokenCombineSlice<true>.
    __aicore__ inline void IssueSlice(const MoeStageCommonConfig& common, const Params& params,
                                      const ExpertLoopState& state, uint32_t rowStart, const WorkRange& owned,
                                      int32_t rowStep = 1)
    {
        if (!initialized_) {
            slots_ = params.tilingData->bf16Decode ? 4U : 2U;
            buffers_ = slots_ == 4U ? InitWaveCombineBuffers<COMBINE_NO_QUANT, true, 4U>(common, scratch_, true)
                                    : InitWaveCombineBuffers<COMBINE_NO_QUANT, false, 2U>(common, scratch_, true);
#ifdef DEEPEP_EP32_NATIVE
            // Direct SwiGLU uses [128,136) KiB, MX scratch starts at 192 KiB, Cube at 208 KiB.
            if (NativeMain96(params.tilingData)) {
                constexpr uint32_t bytes = 4U * 22U * 512U;
                static_assert(140U * 1024U + bytes == WAVE_COMBINE_UB_LIMIT);
                scratch_.rowBufferTensor = LocalTensor<bfloat16_t>(TPosition::VECIN, 140U * 1024U, bytes / 2U);
            }
#endif
            initialized_ = true;
        }
        GlobalTensor<bfloat16_t> source;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(params.workspaceInfo.gmm2MmadResPtr));
        const uint64_t offset = params.peermemInfo.combineSendPtr - params.peermemInfo.rankSyncInWorldPtr;
        for (uint32_t i = 0U; i < owned.count; ++i) {
            const uint32_t slot = nextSlot_;
            Retire(slot);
            const uint32_t row = rowStart + owned.start + static_cast<int32_t>(i) * rowStep;
            const uint64_t globalRow = static_cast<uint64_t>(state.globalTokenStartIndex) + row;
            PreloadWaveCombineMetaInfo(params, scratch_, globalRow, 1U, 0U);
            // Retire already consumed the old completion event, so the sender
            // must use first-use semantics even when wrapping across experts.
            SendWaveCombineToken<COMBINE_NO_QUANT, false>(common, buffers_, scratch_, params, source, offset, globalRow,
                                                          scratch_.metaInfoTensor, slot);
            active_[slot] = true;
            nextSlot_ = (slot + 1U) % slots_;
        }
    }

    __aicore__ inline void Drain()
    {
        if (!active_[0]) return;
        for (uint32_t i = 0; i < slots_; ++i) Retire((nextSlot_ + i) % slots_);
#ifdef DEEPEP_EP32_NATIVE
        SyncFuncStatic<HardEvent::MTE2_S, EVENT_ID0>();
        SyncFuncStatic<HardEvent::MTE2_V, EVENT_ID0>();
#endif
        nextSlot_ = 0U;
    }

private:
    WaveCombineBufferConfig buffers_{};
    WaveCombineScratch scratch_{};
    bool initialized_ = false;
    uint32_t slots_ = 2U;
    bool active_[4]{};
    uint32_t nextSlot_ = 0U;

    __aicore__ inline void Retire(uint32_t slot)
    {
        if (!active_[slot]) return;
        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(slot));
#ifndef DEEPEP_EP32_NATIVE
        // Observe completion on Scalar as well, before allowing V/Scalar to
        // overwrite stage UB. This orders through MTE2, not a global PIPE_ALL.
        SyncFuncStatic<HardEvent::MTE2_S, EVENT_ID0>();
#endif
        active_[slot] = false;
    }
};

}  // namespace MegaMoeImpl
#endif
