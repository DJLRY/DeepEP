// Included in MegaMoeImpl after the common rail helpers.
#pragma once

// Keep the flattened slot in the low half, including holes left by masked IDs.
__simd_vf__ inline void SparseRoutesVF(__ubuf__ uint32_t* ids, __ubuf__ int32_t* dst, __ubuf__ int32_t* count,
                                       uint32_t items, uint32_t first, uint32_t width)
{
    using namespace AscendC::Reg;
    constexpr uint32_t lanes = AscendC::GetVecLen() / 4U;
    auto all = CreateMask<uint32_t, MaskPattern::ALL>();
    RegTensor<int32_t> total, one;
    Duplicate(total, 0, all);
    Duplicate(one, 1, all);
    ClearSpr<SpecialPurposeReg::AR>();
    UnalignRegForStore stream;
    for (uint32_t i = 0; i < items; i += lanes) {
        uint32_t left = items - i;
        auto active = UpdateMask<uint32_t>(left);
        RegTensor<uint32_t> value;
        LoadAlign(value, ids + i);
        Adds(value, value, 0U - first, active);
        MaskReg match;
        Compares<uint32_t, AscendC::CMPMODE::LT>(match, value, width, active);
        RegTensor<int32_t> index, packed;
        Arange(index, static_cast<int32_t>(i));
        Muls(value, value, 65536U, active);
        Add(index, index, reinterpret_cast<RegTensor<int32_t>&>(value), active);
        GatherMask<int32_t, AscendC::Reg::GatherMaskMode::STORE_REG>(packed, index, match);
        StoreUnAlign(dst, packed, stream);
        Add<int32_t, MaskMergeMode::MERGING>(total, total, one, match);
    }
    StoreUnAlignPost(dst, stream);
    RegTensor<int32_t> sum;
    Reduce<ReduceType::SUM>(sum, total, all);
    UnalignRegForStore tail;
    StoreUnAlign<int32_t, PostLiteral::POST_MODE_UPDATE>(count, sum, tail, 1U);
    StoreUnAlignPost(count, tail, 0);
}

// The local sender and paired gateway write disjoint source/token slots. Only the final
// dispatch owner may reorder a row or release its GMM1 credit.
__aicore__ inline void PushE0(const MoeStageCommonConfig& c, const Params& p, GM_ADDR* peers,
                              LocalTensor<int32_t> ids, uint32_t lane, bool remote)
{
    if (lane >= c.tokenNum) return;
    const auto& mem = p.peermemInfo;
    const uint32_t source = remote ? HierarchicalGateway(c.rankId) : c.rankId;
    const uint32_t seq = p.tilingData->hierarchicalSequence;
    auto* data = remote ? mem.relayPayloadPtr : mem.dispatchPacketPtr;
    const uint64_t offset = mem.dispatchPacketPtr - mem.rankSyncInWorldPtr + E0Offset(p.tilingData, source);
    uint32_t selected = 0xffffU;
    if (remote) {
        auto* rail = mem.railTopkIdsRecvPtr + (source / 16U) * CalcRailTopkIdsSlotBytes(p.tilingData);
        const uint32_t bytes = CalcRailTopkIdsSlotDataBytes(c.tokenNum, c.topK);
        RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(rail + bytes) - 1, seq, source);
        GlobalTensor<int32_t> record;
        if (c.tokenNum == 96U && c.topK == 6U) {
            record.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rail + bytes - 128U));
            DataCopy(ids, record, 32U);
            SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
            selected = ids.GetValue(lane);
            if (!selected) return;
        }
        record.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rail));
        AcquireRoutePackets(rail, bytes / RAIL_PACKET_BYTES, seq, ids);
        DataCopy(ids, record, bytes / 4U);
        SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
    }
    LocalTensor<uint8_t> row(TPosition::VECCALC, remote ? 16384U : p.tilingData->routeStripeUbOffset, NATIVE_ROW);
    for (uint32_t t = lane; t < c.tokenNum; t += 16U) {
        if (!(selected & (1U << (t / 16U)))) continue;
        uint32_t targets = 0;
        for (uint32_t k = 0; k < c.topK; ++k) {
            const uint32_t slot = t * c.topK + k;
            const uint32_t id = ids.GetValue(remote ? slot + slot / 127U : slot);
            const uint32_t dst = id / c.moeExpertPerRank;
            if (dst / 16U == c.rankId / 16U && dst != c.rankId && id % c.moeExpertPerRank == 0U)
                targets |= 1U << (dst % 16U);
        }
        if (!targets) continue;
        auto* packet = data + t * NATIVE_ROW;
        if (remote) RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(packet + NATIVE_ROW) - 1, seq, source,
                                   nullptr, lane + 1U);
        GlobalTensor<uint8_t> src, dst;
        src.SetGlobalBuffer(packet);
        DataCopy(row, src, NATIVE_ROW);
        SyncFuncStatic<HardEvent::MTE2_MTE3, SYNC_EVENT_ID3>();
        for (uint32_t r = 0; r < 16U; ++r) {
            if (!(targets & (1U << r))) continue;
            dst.SetGlobalBuffer(peers[c.rankId / 16U * 16U + r] + offset + t * NATIVE_ROW);
            DataCopy(dst, row, NATIVE_ROW);
        }
        SyncFuncStatic<HardEvent::MTE3_MTE2, SYNC_EVENT_ID3>();
    }
}

__aicore__ inline void NativeDispatch(uint32_t job, const MoeStageCommonConfig& c, const Params& p,
                                      GM_ADDR* peers, const SendMaskConfig& cfg, SendMaskScratch& ub)
{
    const uint32_t host = c.rankId / 16U, local = c.rankId % 16U, paired = HierarchicalGateway(c.rankId);
    const uint32_t experts = c.moeExpertPerRank, items = c.tokenNum * c.topK;
    const uint32_t bytes = CalcRailTopkIdsSlotDataBytes(c.tokenNum, c.topK);
    const uint32_t stride = CalcRailTopkIdsSlotDataBytes(p.tilingData->numMaxTokensPerRank, c.topK);
    const auto& mem = p.peermemInfo;
    auto* full = mem.railTopkIdsRecvPtr + host * cfg.railTopkIdsSlotBytes;
    auto* notices = mem.gatherPtr + 32U * stride;  // 16 incoming + 16 stable SQ sources
    const uint32_t seq = p.tilingData->hierarchicalSequence;
    const uint32_t lane = HierarchicalDispatchLane(job);
    auto* roce = HierarchicalRoceScratch(p);
    if (lane < 16U) {
        const uint32_t peer = (1U - host) * 16U + lane;
        GlobalTensor<int32_t> rail;
        rail.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(full));
        LoadRailTopkIdsBatch(cfg, ub, rail, 0, items);
        if (peer != paired) {
            auto packet = ub.topkIndexTensor;
            asc_vf_call<SparseRoutesVF>(reinterpret_cast<__ubuf__ uint32_t*>(ub.topkIdsTensor.GetPhyAddr()),
                reinterpret_cast<__ubuf__ int32_t*>(packet.GetPhyAddr()),
                reinterpret_cast<__ubuf__ int32_t*>(ub.sendCntAccTensor.GetPhyAddr()), items, peer * experts, experts);
            SyncFuncStatic<HardEvent::V_S, SYNC_EVENT_ID2>();
            const uint32_t hits = ub.sendCntAccTensor.GetValue(0);
            if (hits > 126U)
                RocePutBytes(mem.gatherPtr + c.rankId * stride, full, bytes, peer, roce, lane + 1U);
            const uint32_t words = hits <= 30U || hits > 126U ? 32U : 128U;
            packet.SetValue(words - 2U, hits);
            packet.SetValue(words - 1U, static_cast<int32_t>(seq));
            GlobalTensor<int32_t> staging;
            auto* src = notices + (17U + lane) * 512U - words * 4U;
            staging.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(src));
            SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID2>();
            SyncFuncStatic<HardEvent::S_MTE3, SYNC_EVENT_ID2>();
            DataCopy(staging, packet, words);
            SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID2>();
            RocePutBytes(notices + (local + 1U) * 512U - words * 4U, src, words * 4U, peer, roce, lane + 1U);
        }
        SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
        // Last fragment is the lane fence. Keep its data last even when it also hits E0.
        constexpr uint32_t row = NATIVE_ROW;
        PushE0(c, p, peers, ub.topkIdsTensor, lane, false);
        uint32_t need = 0, priority = 0;
        for (uint32_t t = lane; t < c.tokenNum; t += 16U) {
            for (uint32_t k = 0; k < c.topK; ++k) {
                const uint32_t id = ub.topkIdsTensor.GetValue(t * c.topK + k);
                if (id / (16U * experts) != 1U - host) continue;
                need |= 1U << (t / 16U);
                if (id % experts == 0) priority |= 1U << (t / 16U);
            }
        }
        for (uint32_t pass = 0; pass < 3U; ++pass) {
            for (uint32_t t = lane; t < c.tokenNum; t += 16U) {
                const uint32_t bit = 1U << (t / 16U);
                if (pass != (t + 16U >= c.tokenNum ? 2U : (priority & bit) ? 0U : 1U)) continue;
                if (!(need & bit) && pass != 2U) continue;
                const uint32_t size = (need & bit) ? row : 32U;
                const uint32_t offset = (t + 1U) * row - size;
                RocePutBytes(mem.relayPayloadPtr + offset, mem.dispatchPacketPtr + offset,
                             size, paired, roce, lane + 1U);
            }
        }
        if (peer != paired) RoceFinishOutstanding(peer, roce, lane + 1U);
        return;
    }
    // G20 AIV1 builds the transposed count table. Eight AIV0s fan out two local copies each.
    if ((job & 1U) == 0U && job < 16U) {
        const uint64_t offset = mem.gatherPtr - mem.rankSyncInWorldPtr + c.rankId * stride;
        BroadcastRouteBlock(peers, offset, full, bytes, host * 16U + job, 1U, 4U, p, 2U);
    }
    if ((job & 1U) && job >= 41U) return;
    const uint32_t source = !job ? 31U : (job & 1U) ? 27U + (job - 33U) / 2U : job / 2U - 1U;
    auto* record = mem.gatherPtr + source * stride;
    bool loaded = false;
    GlobalTensor<int32_t> routes;
    if (source == paired) {
        record = mem.railTopkIdsRecvPtr + (1U - host) * cfg.railTopkIdsSlotBytes;
        RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(record + bytes) - 1, seq, source);
    } else if (source / 16U != host) {
        auto* end = reinterpret_cast<__gm__ int32_t*>(notices + (source % 16U + 1U) * 512U);
        RoceWaitCommit(end - 1, seq, source, nullptr, local + 1U);
        const uint32_t hits = ReadGmByPassDCache(end - 2);
        if (hits <= 126U) {
            GlobalTensor<int32_t> sparse;
            const uint32_t words = hits <= 30U ? 32U : 128U;
            sparse.SetGlobalBuffer(end - words);
            DataCopy(ub.topkIndexTensor, sparse, words);
            Duplicate<int32_t>(ub.topkIdsTensor, -1, items);
            SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
            SyncFuncStatic<HardEvent::V_S, SYNC_EVENT_ID2>();
            for (uint32_t i = 0; i < hits; ++i) {
                const uint32_t entry = ub.topkIndexTensor.GetValue(i);
                ub.topkIdsTensor.SetValue(entry & 65535U, c.rankId * experts + (entry >> 16));
            }
            SyncFuncStatic<HardEvent::S_V, SYNC_EVENT_ID2>();
            loaded = true;
        }
    }
    if (!loaded) {
        AcquireRoutePackets(record, bytes / RAIL_PACKET_BYTES, seq, ub.topkIndexTensor);
        routes.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(record));
        LoadRailTopkIdsBatch(cfg, ub, routes, 0, items);
    }
    // SendMaskConfig budgets one complete route table, even for a single-token invocation.
    if (!TryRelayCompactRoutes(c, peers, cfg, ub, routes, c.rankId * experts, experts, source,
                               c.tokenNum, items, true)) trap();
    // Release counts last. A consumer that observes the table can immediately read this plan.
    if (source == paired) StoreCompactPlan(c, p, ub.topkIdsTensor);
    PublishRailExpertCounts(c, peers, cfg, ub, c.rankId * experts, experts, source,
                            ((seq >> p.tilingData->arena.domainBits) & 127U) | 128U);
}
