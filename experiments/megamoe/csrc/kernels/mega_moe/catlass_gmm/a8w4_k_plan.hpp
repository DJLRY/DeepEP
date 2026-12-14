// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026
#ifndef MEGA_MOE_A8W4_K_PLAN_H
#define MEGA_MOE_A8W4_K_PLAN_H
#include <cstdint>

namespace MegaMoeImpl::GmmKernel {
#ifdef DEEPEP_EP32_N256
struct CompactL1 {
    static constexpr uint32_t stages = 6;
    static constexpr uint32_t b = 0, a = stages * 65536U;
    static constexpr uint32_t sa = a + stages * 48U * 256U, sb = sa + 2U * 8192U;
    static_assert(sb + 2U * 20480U == 512U * 1024U);
    // AIV0 publishes on 2..7 (ordinary uses 6..7). Keep the context handoff separate.
    static constexpr uint16_t contextEnd = 1, ready = 2, free = 8, scaleFree = free + stages;
    static_assert(contextEnd < ready && ready + stages == free && scaleFree + 2 == 16);
};
#endif
// Shared by AIC and AIV0: B must use exactly the same K window on both cores.
struct A8W4KPlan {
    uint32_t ka;
    uint32_t kb;
};
__aicore__ constexpr inline A8W4KPlan MakeA8W4KPlan(uint32_t m, uint32_t n, bool allowDynamicB)
{
#ifdef DEEPEP_MEGAMOE_ROCE
    const uint32_t kb = allowDynamicB && m <= 128U && n <= 256U ? 512U : 256U;
#else
    const uint32_t kb = allowDynamicB && m <= 256U && n <= 128U ? 512U : 256U;
#endif
    const uint32_t alignedM = (m + 15U) / 16U * 16U;
    if (alignedM == 0U || m >= n) {
        return {kb, kb};
    }
    const uint32_t balancedDepth = (n + 2U * alignedM - 1U) / (2U * alignedM);
#ifdef DEEPEP_MEGAMOE_ROCE
    const uint32_t capacityDepth = (64U * 1024U) / (alignedM * kb);
#else
    const uint32_t capacityDepth = (128U * 1024U) / (alignedM * kb);
#endif
    const uint32_t depth = balancedDepth < capacityDepth ? balancedDepth : capacityDepth;
    return {depth * kb, kb};
}
}  // namespace MegaMoeImpl::GmmKernel
#endif
