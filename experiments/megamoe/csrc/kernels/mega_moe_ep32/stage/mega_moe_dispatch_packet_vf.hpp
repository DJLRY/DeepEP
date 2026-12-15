#pragma once

#include "kernels/mega_moe_common/common/mega_moe_peermem.hpp"
#include "kernel_operator.h"

namespace MegaMoeImpl {
#ifdef DEEPEP_EP32_NATIVE
constexpr uint32_t NATIVE_LANE_ROWS = 6U;
constexpr uint32_t NATIVE_LANE_BYTES = NATIVE_LANE_ROWS * NATIVE_ROW;

// Expand each dense row in place, high addresses first. Each 480 B payload
// becomes two vectors with seven spare words and a publication word.
__simd_vf__ inline void PackLaneRowsVF(__ubuf__ uint32_t* rows, uint32_t sequence, uint16_t count)
{
    using namespace AscendC::Reg;
    constexpr uint32_t lanes = AscendC::GetVecLen() / sizeof(uint32_t);
    static_assert(2U * lanes == RAIL_PACKET_WORDS);
    auto all = CreateMask<uint32_t, MaskPattern::ALL>();
    uint32_t words = DISPATCH_PACKET_DATA / 4U - lanes;
    auto payload = UpdateMask<uint32_t>(words);
    RegTensor<int32_t> index;
    Arange(index, 0);
    MaskReg last;
    Compares<int32_t, AscendC::CMPMODE::EQ>(last, index, static_cast<int32_t>(lanes - 1U), all);
    RegTensor<uint32_t> tail, v;
    Duplicate<uint32_t, MaskMergeMode::ZEROING>(tail, sequence, last);
    for (uint16_t i = 0; i < count; ++i) {
        auto* row = rows + i * (NATIVE_ROW / 4U);
        for (uint16_t j = 0; j < 11; ++j) {
            const uint32_t p = 10U - j;
            auto* src = row + p * (DISPATCH_PACKET_DATA / 4U);
            auto* dst = row + p * RAIL_PACKET_WORDS;
            LoadAlign(v, src + lanes);
            Select(v, v, tail, payload);
            StoreAlign(dst + lanes, v, all);
            LoadAlign(v, src);
            StoreAlign(dst, v, all);
        }
    }
}
#endif

// Emit complete aligned packets from the same UB row as the local contiguous copy.
__simd_vf__ inline void PackDispatchVF(__ubuf__ uint32_t* src, __ubuf__ uint32_t* dst, uint32_t words, uint32_t packets,
                                       uint32_t sequence)
{
    using namespace AscendC::Reg;
    constexpr uint32_t lanes = AscendC::GetVecLen() / sizeof(uint32_t);
    constexpr uint32_t data = DISPATCH_PACKET_DATA / sizeof(uint32_t);
    auto full = CreateMask<uint32_t, MaskPattern::ALL>();
    for (uint32_t p = 0; p < packets; ++p) {
        for (uint32_t off = 0; off < RAIL_PACKET_WORDS; off += lanes) {
            RegTensor<uint32_t> v;
            RegTensor<int32_t> index;
            Arange(index, static_cast<int32_t>(off));
            Duplicate(v, 0U, full);
            uint32_t count = words - p * data;
            count = count > data ? data : count;
            count = count > off ? count - off : 0U;
            auto active = UpdateMask<uint32_t>(count);
            RegTensor<uint32_t> loaded;
            Gather(loaded, src + p * data, reinterpret_cast<RegTensor<uint32_t>&>(index), active);
            Add<uint32_t, MaskMergeMode::MERGING>(v, v, loaded, active);
            MaskReg marker;
            Compares<int32_t, AscendC::CMPMODE::EQ>(marker, index, static_cast<int32_t>(RAIL_PACKET_WORDS - 1), full);
            RegTensor<uint32_t> epoch;
            Duplicate(epoch, sequence, full);
            Add<uint32_t, MaskMergeMode::MERGING>(v, v, epoch, marker);
            StoreAlign(dst + p * RAIL_PACKET_WORDS + off, v, full);
        }
    }
}

}  // namespace MegaMoeImpl
