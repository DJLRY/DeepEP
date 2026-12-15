// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026
#ifndef MEGA_MOE_CATLASS_GROUPED_MATMUL_H
#define MEGA_MOE_CATLASS_GROUPED_MATMUL_H

#include "kernels/mega_moe_common/common/mega_moe_types.hpp"
#include "kernels/mega_moe_common/common/ascend_timer_v2_device.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "block_mmad_a8w4.hpp"
#include "block_prologue_a8w4.hpp"

namespace MegaMoeImpl::GmmKernel {

// Shared CATLASS physical layout choices for grouped matmul.
struct CatlassGroupedMatmulLayouts {
    using LayoutA = Catlass::layout::RowMajor;
    using LayoutC = Catlass::layout::RowMajor;
    using LayoutScaleA = Catlass::layout::RowMajor;
    using LayoutScaleB = Catlass::layout::ColumnMajor;
    using LayoutBias = Catlass::layout::RowMajor;
    using LayoutDequantizedB = Catlass::layout::nZ;
    template <bool IsA8W4, bool IsWeightNZ>
    using LayoutB =
        std::conditional_t<IsA8W4, Catlass::layout::Weight4BitnZ,
                           std::conditional_t<IsWeightNZ, Catlass::layout::nZ, Catlass::layout::ColumnMajor>>;
};

// Shared AIC/AIV0 pipeline mechanics; projection semantics belong to GMM1/GMM2 below.
namespace detail {
template <class Config>
class A8W4MatmulPipeline {
    using C = typename Config::KernelConfig;
    using A = typename C::ElementAType;
    using W = typename C::ElementBType;
    using Out = typename C::ElementCType;
    using SA = typename C::ElementMxScaleAType;
    using SB = typename C::ElementMxScaleBType;
    using Arch = Catlass::Arch::Ascend950;
    using LayoutA = CatlassGroupedMatmulLayouts::LayoutA;
    using LayoutB = CatlassGroupedMatmulLayouts::LayoutB<true, true>;
    using LayoutC = CatlassGroupedMatmulLayouts::LayoutC;
    using LayoutScaleA = CatlassGroupedMatmulLayouts::LayoutScaleA;
    using LayoutScaleB = CatlassGroupedMatmulLayouts::LayoutScaleB;
    using LayoutDequantizedB = CatlassGroupedMatmulLayouts::LayoutDequantizedB;
    using L1 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<256>>;
    using L0 = tla::Shape<tla::Int<256>, tla::Int<256>, tla::Int<128>>;
    using ScaleALayout = decltype(tla::MakeMxScaleLayout<SA, LayoutScaleA, false>(uint32_t{}, uint32_t{}));
    using ScaleBLayout = decltype(tla::MakeMxScaleLayout<SB, LayoutScaleB, true>(uint32_t{}, uint32_t{}));
    using TileCopy =
        Catlass::Gemm::Tile::PackedMxA8W4TileCopyTla<Arch, A, LayoutA, W, LayoutB, A, LayoutDequantizedB, SA,
                                                     ScaleALayout, SB, ScaleBLayout, Out, LayoutC, void, false,
                                                     Catlass::Gemm::Tile::ScaleGranularity::PER_TENSOR>;
    using Policy = Catlass::Gemm::MmadA8W4Mx<Arch, true, false, 16, 1, 2, 2, 2, 2>;
    using Mmad = Catlass::Gemm::Block::MegaMoeBlockMmadA8W4<Policy, L1, L0, A, A, Out, void, TileCopy>;
    using Prologue =
        Catlass::Gemm::Block::MegaMoeBlockPrologueA8W4<Arch, 2, Catlass::Gemm::GemmType<W, LayoutB>,
                                                       Catlass::Gemm::GemmType<A, LayoutDequantizedB>, L1, TileCopy>;
    using Resource = Catlass::Gemm::Block::MegaMoeResource;

    struct Cube : Mmad {
        __aicore__ inline Cube(Resource& resource) : Mmad(resource, 0, false) {}
        __aicore__ inline void Begin(uint32_t depth)
        {
            this->Activate();
            for (uint16_t i = 0; i < (depth == 6U ? 8U : depth); ++i) {
                AscendC::CrossCoreSetFlag<4, PIPE_MTE1>(8 + i);
            }
        }
        __aicore__ inline void End(bool outputDrained, uint32_t depth)
        {
            // Finish GM stores before the base restores the MM layout and the next slice reuses L0C.
            if (!outputDrained) {
                AscendC::SetFlag<AscendC::HardEvent::FIX_S>(0);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_S>(0);
            }
            this->Deactivate();
        }
    };
    struct Vector {
        typename Prologue::Params params;
        Prologue op;
        __aicore__ inline Vector(Resource& resource)
            : params{L1{}, tla::MakeLayout<W, LayoutB>(uint32_t{}, uint32_t{}), false, resource}, op(params, false)
        {
        }
        __aicore__ inline void Begin(uint32_t depth)
        {
            op.Activate();
        }
        __aicore__ inline void End(bool /*outputDrained*/, uint32_t depth)
        {
            // Consume the final free-buffer tokens before another slice reuses the flags/L1.
            for (uint16_t i = 0; i < (depth == 6U ? 8U : depth); ++i) {
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE3>(8 + i);
            }
            op.Deactivate();
        }
    };
    Resource resource_;
    std::conditional_t<g_coreType == AscendC::AIC, Cube, Vector> block_;
    Config config_{};
    struct OperandAddresses {
        GM_ADDR aGlobal = nullptr;
        GM_ADDR bGlobal = nullptr;
        GM_ADDR aScaleGlobal = nullptr;
        GM_ADDR bScaleGlobal = nullptr;
    } addr_;
    GM_ADDR output_ = nullptr;
    bool active_ = false;
    uint32_t depth_ = 2;
#ifdef DEEPEP_EP32_N256
    GM_ADDR panel_ = nullptr;
#ifdef DEEPEP_MEGAMOE_TIMER
    AscendTimerDevice* projectionTimer_ = nullptr;
    bool hasPanel_ = false;
#endif
    __aicore__ inline void SelectPanel(GM_ADDR panel, bool compact)
    {
        // Raw B scales have a separate K lifetime. Streamed scales share the B slot's credit.
        const uint32_t depth = compact ? CompactL1::stages : 2U;
        if (depth != depth_ || (panel_ == nullptr) != (panel == nullptr)) End();
        depth_ = depth;
        panel_ = panel;
        if constexpr (g_coreType == AscendC::AIC) {
            block_.compact = compact;
            block_.panelScale = panel && !compact;
        } else {
            block_.op.scalePanel = compact ? nullptr : panel;
        }
    }

    __aicore__ inline void CheckPanelTile(uint32_t n, uint32_t cols)
    {
        if (panel_ && (cols != 256U || n % 256U || n + cols > config_.n)) {
            SelectPanel(nullptr, false);
            Begin();
        }
    }
#endif
#ifdef DEEPEP_MEGAMOE_ROCE
    bool bypassWeight_ = false;
#endif

#ifdef DEEPEP_MEGAMOE_ROCE
    template <class Element, class Layout>
    __aicore__ inline auto Tensor(GM_ADDR address, const Layout& layout, bool bypass = false)
    {
#else
    template <class Element, class Layout>
    __aicore__ inline auto Tensor(GM_ADDR address, const Layout& layout)
    {
#endif
        AscendC::GlobalTensor<Element> gm;
        gm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(address));
#ifdef DEEPEP_MEGAMOE_ROCE
        if (bypass) gm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
#endif
        return tla::MakeTensor(gm, layout, Catlass::Arch::PositionGM{});
    }

public:
    // Construct fixed buffer views once, without touching shared hardware events.
    __aicore__ inline A8W4MatmulPipeline() : block_(resource_) {}
    A8W4MatmulPipeline(const A8W4MatmulPipeline&) = delete;
    A8W4MatmulPipeline& operator=(const A8W4MatmulPipeline&) = delete;
    __aicore__ inline ~A8W4MatmulPipeline()
    {
        End();
    }

    // Scheduling policies (shared expert, Wave, gate/up) stay in the caller.
    // Only dimensions and GM addresses are consumed by this block adapter.
    template <class ProblemConfig>
    __aicore__ inline void UpdateProblem(const ProblemConfig& config, const GMMAddrInfo& addr, GM_ADDR output)
    {
        using Next = typename ProblemConfig::KernelConfig;
        static_assert(std::is_same_v<A, typename Next::ElementAType> &&
                          std::is_same_v<W, typename Next::ElementBType> &&
                          std::is_same_v<Out, typename Next::ElementCType> &&
                          std::is_same_v<SA, typename Next::ElementMxScaleAType> &&
                          std::is_same_v<SB, typename Next::ElementMxScaleBType>,
                      "Cannot change GMM element types");
#ifdef DEEPEP_MEGAMOE_ROCE
        bypassWeight_ = !Next::IS_SHARED && config.m <= 128U &&
                        ((config.k == 3584U && config.n == 2560U) || (config.k == 1280U && config.n == 3584U) ||
                         (config.k == 5120U && config.n == 4608U) || (config.k == 2304U && config.n == 5120U));
#endif
#ifdef DEEPEP_EP32_N256
        // Row 6 is null if either projection of any expert failed panel validation.
        const auto bases = reinterpret_cast<uint64_t>(addr.bGlobal) | reinterpret_cast<uint64_t>(addr.panel);
        const bool eligible = addr.panel && !C::IS_SHARED && !Next::IS_SHARED && !(bases & 31U) &&
                              ((config.n == 4608U && config.k == 5120U) || (config.n == 5120U && config.k == 2304U));
        const bool compact = eligible && config.m >= 33U && config.m <= 48U &&
                             (config.k == 5120U || addr.activationToGmm2Flag);
        SelectPanel(eligible ? addr.panel : nullptr, compact);
#ifdef DEEPEP_MEGAMOE_TIMER
        projectionTimer_ = Next::IS_SHARED ? nullptr : addr.timer;
        hasPanel_ = addr.panel != nullptr;
#endif
#endif
#ifdef DEEPEP_EP32_NATIVE
        if constexpr (g_coreType == AscendC::AIC) {
            block_.prefix = config.k == 2304U && config.m <= 128U ? addr.activationToGmm2Flag : nullptr;
            block_.early512 = addr.expert >= 11U && config.m >= 33U && config.m <= 48U;
        }
#endif
        config_.m = config.m;
        config_.n = config.n;
        config_.k = config.k;
        config_.scaleK = config.scaleK;
        addr_ = {addr.aGlobal, addr.bGlobal, addr.aScaleGlobal, addr.bScaleGlobal};
        output_ = output;
        if constexpr (g_coreType == AscendC::AIV) {
#if defined(DEEPEP_MEGAMOE_TIMER) && defined(DEEPEP_EP32_NATIVE)
            block_.op.timer = addr.timer;
#endif
#ifdef DEEPEP_EP32_N256
            block_.params.layoutPrologueB = tla::MakeLayout<W, LayoutB>(config.k, 256U);
#else
            block_.params.layoutPrologueB = tla::MakeLayout<W, LayoutB>(config.k, config.n);
#endif
        }
    }

    __aicore__ inline void Begin()
    {
        if constexpr (g_coreType == AscendC::AIV) {
            if (AscendC::GetSubBlockIdx() != 0) {
                return;
            }
        }
        if (!active_) {
            block_.Begin(depth_);
            active_ = true;
        }
    }

    // Release shared event IDs and scratch before a different pipeline takes ownership.
    __aicore__ inline void End(bool outputDrained = false)
    {
        if (active_) {
            block_.End(outputDrained, depth_);
#ifdef DEEPEP_EP32_N256
            // Do not issue new credits on 8..15 until AIV0 has collected every old one.
            if constexpr (g_coreType == AscendC::AIC) {
                AscendC::CrossCoreWaitFlag<4, PIPE_MTE1>(CompactL1::contextEnd);
            } else {
                AscendC::CrossCoreSetFlag<4, PIPE_MTE3>(CompactL1::contextEnd);
            }
#endif
            active_ = false;
        }
    }

protected:
    __aicore__ inline bool ComputeProjection(uint32_t m, uint32_t weightN, uint32_t rows, uint32_t cols,
                                             uint32_t outputN, __gm__ int32_t* credit = nullptr, int32_t sequence = 0)
    {
#ifdef DEEPEP_EP32_N256
        CheckPanelTile(weightN, cols);
#endif
        auto a = Tensor<A>(addr_.aGlobal, tla::MakeLayout<A, LayoutA>(config_.m, config_.k));
        auto sa =
            Tensor<SA>(addr_.aScaleGlobal, tla::MakeMxScaleLayout<SA, LayoutScaleA, false>(config_.m, config_.scaleK));
        auto sb =
            Tensor<SB>(addr_.bScaleGlobal, tla::MakeMxScaleLayout<SB, LayoutScaleB, true>(config_.scaleK, config_.n));
        auto c = Tensor<Out>(output_, tla::MakeLayout<Out, LayoutC>(config_.m, config_.n));
        auto tileA = tla::GetTile(a, tla::MakeCoord(m, 0), tla::MakeShape(rows, config_.k));
        auto tileSA = tla::GetTile(sa, tla::MakeCoord(m, 0), tla::MakeShape(rows, config_.scaleK));
        auto tileSB = tla::GetTile(sb, tla::MakeCoord(0, weightN), tla::MakeShape(config_.scaleK, cols));
        auto tileC = tla::GetTile(c, tla::MakeCoord(m, outputN), tla::MakeShape(rows, cols));
        const bool direct = block_(tileA, tileC, Catlass::GemmCoord{rows, cols, config_.k}, tileSA, tileSB,
                                   config_.m < 256U, credit, sequence);
#if defined(DEEPEP_MEGAMOE_TIMER) && defined(DEEPEP_EP32_N256)
        if (projectionTimer_) {
            using T = AscendTimerDevice;
            if (depth_ == CompactL1::stages)
                ++projectionTimer_->native[config_.k == 2304U ? T::DownGm : direct ? T::UpUb : T::UpGm];
            else
                ++projectionTimer_->native[panel_ ? T::PanelTiles : hasPanel_ ? T::UnsupportedTile : T::NoPanel];
        }
#endif
        return direct;
    }

    __aicore__ inline void DequantizeWeight(uint32_t weightN, uint32_t rows, uint32_t cols)
    {
#ifdef DEEPEP_MEGAMOE_ROCE
        auto base = addr_.bGlobal;
#ifdef DEEPEP_EP32_NATIVE
        const uint32_t tile = weightN / 256U;
#ifdef DEEPEP_EP32_N256
        CheckPanelTile(weightN, cols);
        if (depth_ == CompactL1::stages) {
            auto* w = base + weightN * (config_.k / 2U);
            if (config_.k == 5120U) block_.op.template Compact<20>(w, panel_, tile, block_.params);
            else block_.op.template Compact<9>(w, panel_, tile, block_.params);
            return;
        }
        base += tile * 256U * (config_.k / 2U);
        weightN %= 256U;
#endif
        // The N256 base already selects the column block. Plain NZ still uses its full K32 pitch.
        const uint32_t pitch = tla::get<1>(block_.params.layoutPrologueB.originShape());
        if (!C::IS_SHARED && cols == 256U && weightN % 256U == 0U && weightN + cols <= pitch &&
            pitch % 16U == 0U && (pitch - 256U) / 2U <= 65535U && config_.k >= 128U && config_.k % 128U == 0U &&
            (reinterpret_cast<uint64_t>(base) & 31U) == 0U) {
            const auto plan = MakeA8W4KPlan(rows, cols, config_.m < 256U);
            block_.op.StreamNativeW4(base + weightN * 16U, config_.k, pitch, plan.kb, bypassWeight_, tile,
                                     block_.params);
            return;
        }
#endif
        auto b = Tensor<W>(base, block_.params.layoutPrologueB, bypassWeight_);
#else
        auto b = Tensor<W>(addr_.bGlobal, block_.params.layoutPrologueB);
#endif
        auto tileB = tla::GetTile(b, tla::MakeCoord(0, weightN), tla::MakeShape(config_.k, cols));
        block_.op(tileB, Catlass::GemmCoord{rows, cols, config_.k}, block_.params, config_.m < 256U);
    }
};

}  // namespace detail

// Routed GMM1 consumes offline-packed [gate128, up128] in one N256 projection.
// Shared GMM1 retains planar weights and its independently scheduled N192 tiles.
// Routed GMM2 uses a single down projection on the same pipeline when its wave owns the scratch.
template <class Config>
class CatlassGmm1 : private detail::A8W4MatmulPipeline<Config> {
    bool fused_ = false;
    bool planarSingle_ = false;
    uint32_t halfN_ = 0;
    using Pipeline = detail::A8W4MatmulPipeline<Config>;

public:
    __aicore__ inline CatlassGmm1() = default;
    using Pipeline::Begin;
    using Pipeline::End;

    template <class ProblemConfig>
    __aicore__ inline void UpdateProblem(const ProblemConfig& config, const GMMAddrInfo& addr, bool down = false)
    {
        Pipeline::UpdateProblem(config, addr, down ? addr.gmm2OutGlobal : addr.gmm1OutGlobal);
        fused_ = !down && ProblemConfig::FUSED_GATE_UP;
        planarSingle_ = down || config.sharedPolicy.decode;
        halfN_ = config.outputN;
    }
    __aicore__ inline bool Compute(uint32_t m, uint32_t n, uint32_t rows, uint32_t cols,
                                   __gm__ int32_t* credit = nullptr, int32_t sequence = 0)
    {
        // Logical activation columns map to contiguous gate/up pairs in GM.
        if (fused_) {
            return Pipeline::ComputeProjection(m, n * 2U, rows, cols * 2U, n * 2U, credit, sequence);
        }
        Pipeline::ComputeProjection(m, n, rows, cols, n);
        if (!planarSingle_) Pipeline::ComputeProjection(m, n + halfN_, rows, cols, n + halfN_);
        return false;
    }
    __aicore__ inline void Dequantize(uint32_t n, uint32_t rows, uint32_t cols)
    {
        if (fused_) {
            Pipeline::DequantizeWeight(n * 2U, rows, cols * 2U);
        } else {
            Pipeline::DequantizeWeight(n, rows, cols);
            if (!planarSingle_) {
                Pipeline::DequantizeWeight(n + halfN_, rows, cols);
            }
        }
    }
};

}  // namespace MegaMoeImpl::GmmKernel
#endif
