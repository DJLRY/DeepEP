/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See third-party/cann.LICENSE for the full text of the License.
 */
// Modified by SimpleBright_Man 2026

#ifndef MEGA_MOE_CATLASS_BLOCK_PROLOGUE_A8W4_HPP
#define MEGA_MOE_CATLASS_BLOCK_PROLOGUE_A8W4_HPP

#include "kernels/mega_moe_common/catlass_gmm/resource.hpp"
#include "a8w4_k_plan.hpp"
#include "catlass/catlass.hpp"
#include "catlass/coord.hpp"
#include "catlass/numeric_size.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/helper.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/epilogue/tile/tile_copy.hpp"
#include "tla/layout.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Gemm::Block {
struct PackedNzFp4 {
    static constexpr uint32_t UB_STAGES = 4;

    __aicore__ static inline void Decode(__ubuf__ uint8_t* in, __ubuf__ uint8_t* out, uint16_t vectors)
    {
#ifdef DEEPEP_MEGAMOE_ROCE
        if (vectors > 1U && vectors % 2U == 0U) {
            RegComputeNz<true>(in, out, vectors / 2U);
            return;
        }
#endif
        RegComputeNz<false>(in, out, vectors);
    }

    template <class Element>
    __aicore__ static inline void StoreL1(const AscendC::LocalTensor<Element>& dst,
                                         const AscendC::LocalTensor<Element>& src, uint16_t vectors)
    {
        constexpr uint16_t blocks = AscendC::GetVecLen() / 32U;
        AscendC::DataCopyParams gather(vectors, blocks, (UB_STAGES - 1U) * blocks, 0);
        AscendC::DataCopy(dst, src, gather);
    }

    template <bool Pair, uint32_t Stride = UB_STAGES>
    CATLASS_DEVICE_SIMD_VF void RegComputeNz(__ubuf__ uint8_t* in, __ubuf__ uint8_t* out, uint16_t iterations)
    {
        using namespace AscendC::Reg;
        constexpr uint32_t inStep = AscendC::GetVecLen() / 2U;
        constexpr uint32_t outStep = AscendC::GetVecLen() * Stride;
        // For a single vector in slot 3, even forming out + outStep can leave the slot.
        auto in1 = in + (Pair ? inStep : 0U);
        auto out1 = out + (Pair ? outStep : 0U);
        auto all = CreateMask<uint8_t, MaskPattern::ALL>();
        auto alternate = CreateMask<uint16_t, MaskPattern::ALL>();
        RegTensor<int8_t> four, zero, shifts, right, bits, a, b;
        Duplicate<int8_t, MaskMergeMode::ZEROING>(four, 4, all);
        Duplicate<int8_t, MaskMergeMode::ZEROING>(zero, 0, all);
        Duplicate<int8_t, MaskMergeMode::ZEROING>(right, 2, all);
        Duplicate<int8_t, MaskMergeMode::ZEROING>(bits, static_cast<int8_t>(0x9C), all);
        Select(shifts, four, zero, alternate);
        for (uint16_t i = 0; i < iterations; ++i) {
            auto src = CreateAddrReg<uint8_t>(i, (Pair ? 2U : 1U) * inStep);
            auto dst = CreateAddrReg<uint8_t>(i, (Pair ? 2U : 1U) * outStep);
            LoadAlign<uint8_t, LoadDist::DIST_US_B8>(reinterpret_cast<RegTensor<uint8_t>&>(a), in, src);
            if constexpr (Pair) {
                LoadAlign<uint8_t, LoadDist::DIST_US_B8>(reinterpret_cast<RegTensor<uint8_t>&>(b), in1, src);
            }
            ShiftLeft(a, a, shifts, all);
            if constexpr (Pair) ShiftLeft(b, b, shifts, all);
            ShiftRight(a, a, right, all);
            if constexpr (Pair) ShiftRight(b, b, right, all);
            And(a, a, bits, all);
            if constexpr (Pair) And(b, b, bits, all);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(out, reinterpret_cast<RegTensor<uint8_t>&>(a), dst, all);
            if constexpr (Pair) {
                StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(out1, reinterpret_cast<RegTensor<uint8_t>&>(b), dst, all);
            }
        }
    }
};

template <class ArchTag, uint32_t L1B_STAGES_, class InType_, class OutType_, class TileShapeL1_, class TileCopy_>
struct MegaMoeBlockPrologueA8W4 {
public:
    using DispatchPolicy = MxA8W4Prologue<ArchTag, L1B_STAGES_>;
    using ElementIn = typename InType_::Element;
    using ElementOut = typename OutType_::Element;
    using LayoutIn = typename InType_::Layout;
    using LayoutOut = typename OutType_::Layout;
    using TileShapeL1 = TileShapeL1_;
    using TileCopy = TileCopy_;
    using LayoutPrologueB = typename TileCopy::LayoutPrologueB;

    static constexpr uint32_t L1B_STAGES = DispatchPolicy::L1B_STAGES;
#if defined(DEEPEP_MEGAMOE_TIMER) && defined(DEEPEP_EP32_NATIVE)
    AscendTimerDevice* timer = nullptr;
#endif

    struct Params {
        TileShapeL1 tileShapeL1;
        LayoutPrologueB layoutPrologueB;
        bool hasBias;
        MegaMoeResource& resource;
    };

    static_assert(std::is_same_v<LayoutIn, layout::Weight4BitnZ>, "MegaMoE requires packed NZ weights");
    static_assert(tla::get<1>(TileShapeL1{}) * tla::get<2>(TileShapeL1{}) <= 64 * 1024,
                  "Single-AIV weight output exceeds its UB stage");
    static_assert(L1B_STAGES == 2, "MegaMoE uses two weight stages");

    CATLASS_DEVICE
    MegaMoeBlockPrologueA8W4(const Params& params, bool activate = true)
    {
        // Persistent GMM1 contexts also exist on AIV1, which owns no prologue resources.
        if (AscendC::GetSubBlockIdx() != 0) {
            return;
        }
        for (uint32_t i = 0; i < L1B_STAGES; i++) {
            // Assign L1/L0A/L0B space for each stages
#ifdef DEEPEP_MEGAMOE_ROCE
            l1BTensorList[i] = params.resource.l1Buf.template GetBufferByByte<ElementOut>(i * 256U * 1024U);
#else
            l1BTensorList[i] = params.resource.l1Buf.template GetBufferByByte<ElementOut>(i * 384U * 1024U);
#endif
        }
        // Packed inputs occupy [0,64KiB); the four
        // output slots interleave 256-byte vectors throughout [64,192KiB).
        for (uint32_t i = 0; i < UB_STAGES; i++) {
            ubCastInTensor[i] = params.resource.ubBuf.template GetBufferByByte<ElementIn>(i * 16U * 1024U);
            ubCastOutTensor[i] = params.resource.ubBuf.template GetBufferByByte<ElementOut>(64U * 1024U + i * 256U);
            ubEventList[i] = i;
        }
        if (activate) {
            Activate();
        }
    }

    CATLASS_DEVICE
    void Activate()
    {
        if (active_ || AscendC::GetSubBlockIdx() != 0) {
            return;
        }
        l1BListId = ubListId = 0;
#ifdef DEEPEP_EP32_N256
        scaleBank = 0;
        if (scalePanel) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(scaleEvent);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(scaleEvent);
        }
#endif
        for (uint32_t i = 0; i < UB_STAGES; ++i) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ubEventList[i]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ubEventList[i]);
        }
        active_ = true;
    }

    CATLASS_DEVICE
    void Deactivate()
    {
        if (!active_) {
            return;
        }
        for (uint32_t i = 0; i < UB_STAGES; i++) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ubEventList[i]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ubEventList[i]);
        }
#ifdef DEEPEP_EP32_N256
        if (scalePanel) {
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(scaleEvent);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(scaleEvent);
        }
#endif
        active_ = false;
    }

    CATLASS_DEVICE
    ~MegaMoeBlockPrologueA8W4()
    {
        Deactivate();
    }

#ifdef DEEPEP_EP32_N256
    uint32_t scaleBank = 0;
    __gm__ uint8_t* scalePanel = nullptr;
    static constexpr uint16_t scaleEvent = PackedNzFp4::UB_STAGES;
    template <uint32_t Bits>
    CATLASS_DEVICE_SIMD_VF void ExpandScale(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst, uint8_t base, uint16_t steps)
    {
        using namespace AscendC::Reg;
        auto all = CreateMask<uint8_t, MaskPattern::ALL>();
        RegTensor<uint8_t> packed, delta, mask, shift;
        Duplicate(mask, static_cast<uint8_t>((1U << Bits) - 1U), all);
        for (uint16_t i = 0; i < steps * Bits; ++i) {
            LoadAlign(packed, src + i * 256U);
            for (uint16_t j = 0; j < 8U / Bits; ++j) {
                Duplicate(shift, static_cast<uint8_t>(j * Bits), all);
                ShiftRight(reinterpret_cast<RegTensor<int8_t>&>(delta), reinterpret_cast<RegTensor<int8_t>&>(packed),
                           reinterpret_cast<RegTensor<int8_t>&>(shift), all);
                And(delta, delta, mask, all);
                Adds(delta, delta, base, all);
                StoreAlign(dst + (i * (8U / Bits) + j) * 256U, delta, all);
            }
        }
    }

    template <uint32_t Steps>
    CATLASS_DEVICE void Compact(__gm__ uint8_t* weights, __gm__ uint8_t* panel, uint32_t tile, const Params& params)
    {
        using namespace AscendC;
        using Plan = MegaMoeImpl::GmmKernel::CompactL1;
        constexpr uint32_t window = Steps == 20 ? 10U : 9U;
        const uint32_t header = ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(panel));
        const bool narrow = header & 256U;
        GlobalTensor<uint8_t> w, scales;
        w.SetGlobalBuffer(weights);
        w.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        scales.SetGlobalBuffer(panel + 32U + tile * Steps * 1024U);
        scales.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        auto ub = [&](uint32_t offset) __aicore__ {
            return params.resource.ubBuf.template GetBufferByByte<uint8_t>(offset);
        };
        // One W4 lookahead needs only two packed slots. KiB: packed [0,64), expanded [64,192),
        // codes [192,204), decoded scales [204,224). The scale DMA events never alias a W4 slot.
        static_assert(ArchTag::UB_SIZE >= 224U * 1024U);
        constexpr uint16_t codeSlot = 3, scaleSlot = 2;
        auto codes = ub(192U * 1024U);
        auto decoded = ub(204U * 1024U);
        auto prefetch = [&](uint32_t i) __aicore__ {
            WaitFlag<HardEvent::V_MTE2>(i & 1U);
            DataCopy(ub((i & 1U) * 32768U), w[i * 32768U], 32768U);
            SetFlag<HardEvent::MTE2_V>(i & 1U);
        };
        prefetch(0);
        for (uint32_t i = 0; i < Steps; ++i) {
            const uint32_t slot = i & 1U;
            const bool refresh = i % window == 0;
            if (refresh) {
                WaitFlag<HardEvent::V_MTE2>(codeSlot);
                auto src = scales[i * 1024U];
                if (narrow) {
                    DataCopy(codes, src, DataCopyParams{window / 2U, 32U, 32U, 0U});
                    if constexpr (Steps == 9) DataCopy(codes[4096U], src[8192U], 512U);
                } else DataCopy(codes, src, window * 1024U);
                SetFlag<HardEvent::MTE2_V>(codeSlot);
#ifdef DEEPEP_MEGAMOE_TIMER
                if (timer) {
                    ++timer->native[AscendTimerDevice::ScaleWindows];
                    timer->native[AscendTimerDevice::ScaleBytes] += window * (narrow ? 512U : 1024U);
                }
#endif
            }
            if (i + 1U < Steps) prefetch(i + 1U);
            auto packed = ub(slot * 32768U);
            auto expanded = ub(64U * 1024U + slot * 65536U);
            WaitFlag<HardEvent::MTE2_V>(slot);
            WaitFlag<HardEvent::MTE3_V>(slot);
            PackedNzFp4::RegComputeNz<true, 1>(reinterpret_cast<__ubuf__ uint8_t*>(packed.GetPhyAddr()),
                                               reinterpret_cast<__ubuf__ uint8_t*>(expanded.GetPhyAddr()), 128);
            SetFlag<HardEvent::V_MTE2>(slot);
            if (refresh) {
                WaitFlag<HardEvent::MTE2_V>(codeSlot);
                WaitFlag<HardEvent::MTE3_V>(scaleSlot);
                auto* src = reinterpret_cast<__ubuf__ uint8_t*>(codes.GetPhyAddr());
                auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(decoded.GetPhyAddr());
                if (narrow) ExpandScale<2>(src, dst, header & 255U, window);
                else ExpandScale<4>(src, dst, header & 255U, window);
                SetFlag<HardEvent::V_MTE2>(codeSlot);
                SetFlag<HardEvent::V_MTE3>(scaleSlot);
                CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(Plan::scaleFree + scaleBank);
                WaitFlag<HardEvent::V_MTE3>(scaleSlot);
                DataCopy(params.resource.l1Buf.template GetBufferByByte<uint8_t>(Plan::sb + scaleBank * 20480U),
                         decoded, window * 2048U);
                SetFlag<HardEvent::MTE3_V>(scaleSlot);
                scaleBank ^= 1U;
            }
            SetFlag<HardEvent::V_MTE3>(slot);
            CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(Plan::free + l1BListId);
            WaitFlag<HardEvent::V_MTE3>(slot);
            DataCopy(params.resource.l1Buf.template GetBufferByByte<uint8_t>(l1BListId * 65536U), expanded,
                     DataCopyParams{1U, 2048U, 0U, 0U});
            SetFlag<HardEvent::MTE3_V>(slot);
            CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(Plan::ready + l1BListId);
            l1BListId = (l1BListId + 1U) % Plan::stages;
        }
    }
#endif

#ifdef DEEPEP_EP32_NATIVE
    // Each K128 chunk is four K32 rows of 4096 packed bytes. The DMA gap is in 32-byte blocks.
    CATLASS_DEVICE void StreamNativeW4(__gm__ uint8_t* base, uint32_t k, uint32_t pitch, uint32_t window, bool bypass,
                                        uint32_t tile, const Params& params)
    {
        AscendC::GlobalTensor<uint8_t> w;
        w.SetGlobalBuffer(base);
        if (bypass) w.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        const AscendC::DataCopyParams copy(pitch == 256U ? 1U : 4U, pitch == 256U ? 512U : 128U,
                                           static_cast<uint16_t>((pitch - 256U) / 2U), 0U);
#ifdef DEEPEP_EP32_N256
        // Ordinary W4 occupies [0,192) KiB. One physical K512 needs 2 KiB codes and 4 KiB decoded.
        static_assert(ArchTag::UB_SIZE >= 198U * 1024U);
        auto codes = params.resource.ubBuf.template GetBufferByByte<uint8_t>(192U * 1024U);
        auto decoded = params.resource.ubBuf.template GetBufferByByte<uint8_t>(194U * 1024U);
        AscendC::GlobalTensor<uint8_t> scales;
        uint32_t header = 0;
        if (scalePanel) {
            header = AscendC::ReadGmByPassDCache(reinterpret_cast<__gm__ int32_t*>(scalePanel));
            scales.SetGlobalBuffer(scalePanel + 32U + tile * k * 4U);
            scales.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
#endif
        for (uint32_t first = 0; first < k; first += window) {
            const uint32_t count = Min(window, k - first);
#ifdef DEEPEP_EP32_N256
            const uint32_t half = first % 512U;
            const uint32_t steps = (k - first >= 512U) ? 2U : 1U;
            if (scalePanel && !half) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(scaleEvent);
                const uint32_t bytes = steps * (header & 256U ? 512U : 1024U);
                AscendC::DataCopy(codes, scales[first * 4U], bytes);
#ifdef DEEPEP_MEGAMOE_TIMER
                if (timer) timer->native[AscendTimerDevice::ReadBytes] += bytes;
#endif
            }
#endif
            for (uint32_t offset = 0; offset < count; offset += 128U) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ubListId);
                auto packed = ubCastInTensor[ubListId].template ReinterpretCast<uint8_t>();
                AscendC::DataCopy(packed, w[(first + offset) * (pitch / 2U)], copy);
                DecodeNz(l1BTensorList[l1BListId][offset * 256U], 32768U / AscendC::GetVecLen(), offset == 0U);
                ubListId = (ubListId + 1U) % UB_STAGES;
            }
#ifdef DEEPEP_EP32_N256
            if (scalePanel) {
                // DecodeNz acquired the B slot and fenced MTE2, including the preceding code load.
#ifdef DEEPEP_MEGAMOE_TIMER
                if (timer) {
                    ++timer->native[AscendTimerDevice::RegularWindows];
                    timer->native[AscendTimerDevice::CodeBytes] += count * (header & 256U ? 2U : 4U);
                }
#endif
                if (!half) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(scaleEvent);
                    auto* src = reinterpret_cast<__ubuf__ uint8_t*>(codes.GetPhyAddr());
                    auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(decoded.GetPhyAddr());
                    if (header & 256U) ExpandScale<2>(src, dst, header & 255U, steps);
                    else ExpandScale<4>(src, dst, header & 255U, steps);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(scaleEvent);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(scaleEvent);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(scaleEvent);
                }
                auto sb = params.resource.l1Buf.template GetBufferByByte<uint8_t>((224U + l1BListId * 256U) * 1024U);
                // Split K512 within each N16 group. The final standalone K256 is already contiguous.
                if (count == 256U && (half || steps == 2U))
                    AscendC::DataCopy(sb, decoded[half / 2U], AscendC::DataCopyParams{16U, 4U, 4U, 0U});
                else
                    AscendC::DataCopy(sb, decoded, count * 8U);
                if (half || count == 512U || steps == 1U)
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(scaleEvent);
            }
#endif
            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(AIV_SYNC_AIC_FLAG + l1BListId);
            l1BListId = (l1BListId + 1U) % L1B_STAGES;
        }
#ifdef DEEPEP_MEGAMOE_TIMER
        if (timer) timer->native[pitch == 256U ? AscendTimerDevice::W4Contiguous : AscendTimerDevice::W4Pitched] += k / 128U;
#endif
    }
#endif

    template <class TensorBIn, class ActualBlockShape>
    CATLASS_DEVICE void operator()(const TensorBIn& bGlobal, const ActualBlockShape& actualBlockShape,
                                   const Params& params, bool allowDynamicB = false)
    {
        uint32_t kSize = tla::get<0>(params.layoutPrologueB.originShape());
        const auto kPlan =
            MegaMoeImpl::GmmKernel::MakeA8W4KPlan(actualBlockShape.m(), actualBlockShape.n(), allowDynamicB);
        const uint32_t kL1Size = kPlan.kb;
#ifdef DEEPEP_MEGAMOE_ROCE
        const uint32_t n16 = CeilDiv(static_cast<uint32_t>(actualBlockShape.n()), 16U) * 16U;
        const uint32_t chunkK = Min(kL1Size / 2U, 64U * (32768U / (64U * n16)));
#else
        const uint32_t chunkK = kL1Size / 2U;
#endif
        const uint32_t kGmLoop = CeilDiv(kSize, kL1Size);

        // AIV1 runs dispatch/epilogue concurrently and must never enter this pipeline.
        if (AscendC::GetSubBlockIdx() != 0) {
            return;
        }
        for (uint32_t kLoopIdx = 0; kLoopIdx < kGmLoop; ++kLoopIdx) {
            uint32_t actualK = Min(kL1Size, kSize - kLoopIdx * kL1Size);
            auto layout = tla::MakeLayout<ElementOut, LayoutOut>(kL1Size, actualBlockShape.n());
            auto tensorL1B = tla::MakeTensor(l1BTensorList[l1BListId], layout, Arch::PositionL1{});
            for (uint32_t offset = 0; offset < actualK; offset += chunkK) {
                const uint32_t count = Min(chunkK, actualK - offset);
                auto gmTile = GetTile(bGlobal, tla::MakeCoord(kLoopIdx * kL1Size + offset, 0),
                                      tla::MakeShape(count, actualBlockShape.n()));
                auto l1Tile =
                    GetTile(tensorL1B, tla::MakeCoord(offset, 0), tla::MakeShape(count, actualBlockShape.n()));
                ProcessL1Nz(l1Tile, gmTile, offset == 0U);
                ubListId = (ubListId + 1U) % UB_STAGES;
            }
            // Publish only after all chunks are stored in the same L1 B slot.
            AscendC::CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(AIV_SYNC_AIC_FLAG + l1BListId);
            l1BListId = (l1BListId + 1) % L1B_STAGES;
        }
    }

    template <class TensorOut, class TensorIn>
    __aicore__ inline void ProcessL1Nz(const TensorOut& tensorOut, const TensorIn& tensorIn, bool firstHalf)
    {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ubEventList[ubListId]);
        uint32_t shapeN;
        uint32_t shapeK;

        shapeN = tla::get<1, 0>(tensorIn.shape()) * tla::get<1, 1>(tensorIn.shape());  // nZ
        shapeK = tla::get<0, 0>(tensorIn.shape()) * tla::get<0, 1>(tensorIn.shape());

        auto layoutCastIn = tla::MakeLayout<ElementOut, layout::Weight4BitnZ>(shapeK, shapeN);

        auto tensorCastIn = tla::MakeTensor(ubCastInTensor[ubListId], layoutCastIn, Catlass::Arch::PositionUB{});

        CopyNzInWeightTensor(tensorCastIn, tensorIn);

        const auto& shape = tensorCastIn.shape();
        const uint16_t vectors = tla::get<0, 0>(shape) * tla::get<0, 1>(shape) * tla::get<1, 0>(shape) *
                                 tla::get<1, 1>(shape) / AscendC::GetVecLen();
        DecodeNz(tensorOut.data()[tensorOut.layout()(tensorOut.coord())], vectors, firstHalf);
    }

    __aicore__ inline void DecodeNz(const AscendC::LocalTensor<ElementOut>& dst, uint16_t vectors, bool firstHalf)
    {
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ubEventList[ubListId]);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ubEventList[ubListId]);

        if (firstHalf) {
            AscendC::CrossCoreWaitFlag<SYNC_MODE, PIPE_MTE3>(AIC_SYNC_AIV_FLAG + l1BListId);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ubEventList[ubListId]);

        PackedNzFp4::Decode(reinterpret_cast<__ubuf__ uint8_t*>(ubCastInTensor[ubListId].GetPhyAddr()),
                            reinterpret_cast<__ubuf__ uint8_t*>(ubCastOutTensor[ubListId].GetPhyAddr()), vectors);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ubEventList[ubListId]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ubEventList[ubListId]);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ubEventList[ubListId]);

        PackedNzFp4::StoreL1(dst, ubCastOutTensor[ubListId], vectors);

        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ubEventList[ubListId]);
    }

    template <class TensorDst, class TensorSrc>
    __aicore__ inline void CopyNzInWeightTensor(TensorDst const& dstTensor, TensorSrc const& srcTensor)
    {
        uint32_t blockCount = tla::get<0, 1>(srcTensor.shape());
        uint32_t blockLen = tla::get<0, 1>(dstTensor.stride()) >> 1;
        AscendC::DataCopyExtParams repeatParams;

        repeatParams.blockCount = blockCount;
        repeatParams.blockLen = blockLen;
        repeatParams.srcStride = (tla::get<0, 1>(srcTensor.stride()) - tla::get<0, 1>(dstTensor.stride())) >> 1;
        repeatParams.dstStride = 0;

        auto dstOffset = dstTensor.layout()(dstTensor.coord());
        auto srcOffset = srcTensor.layout()(srcTensor.coord());
        AscendC::DataCopyPadExtParams<typename TensorDst::Element> padParams;
        AscendC::DataCopyPad(dstTensor.data()[dstOffset], srcTensor.data()[srcOffset], repeatParams, padParams);
    }

    static constexpr int32_t SYNC_MODE = 4;
    constexpr static uint16_t AIV_SYNC_AIC_FLAG = 6;
    constexpr static uint16_t AIC_SYNC_AIV_FLAG = 8;

    static constexpr uint32_t UB_STAGES = PackedNzFp4::UB_STAGES;

    bool active_ = false;
    uint32_t l1BListId{0};
    uint32_t ubListId{0};
    int32_t ubEventList[UB_STAGES];

    AscendC::LocalTensor<ElementIn> ubCastInTensor[UB_STAGES];
    AscendC::LocalTensor<ElementOut> ubCastOutTensor[UB_STAGES];
    AscendC::LocalTensor<ElementOut> l1BTensorList[L1B_STAGES];
};
}  // namespace Catlass::Gemm::Block

#endif
