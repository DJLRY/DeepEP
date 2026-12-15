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

// Source and token identify a single packet row even if multiple routes need it.
__aicore__ inline void PushRow(const Params& p, GM_ADDR* peers, LocalTensor<uint8_t> row, uint32_t rank,
                              uint32_t source, uint32_t t, uint32_t targets)
{
    const auto& mem = p.peermemInfo;
    const uint64_t offset = mem.dispatchPacketPtr - mem.rankSyncInWorldPtr + E0Offset(p.tilingData, source) + t * NATIVE_ROW;
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer((rank == source ? mem.dispatchPacketPtr : mem.relayPayloadPtr) + t * NATIVE_ROW);
    if (source != rank && t + 16U >= p.tilingData->bs) {
        // The last SQ fence can still be in flight. Restore the eleventh MTE packet tail.
        DataCopyPad(row, src, {1U, NATIVE_ROW - 4U, 0U, 0U, 0U}, {false, 0U, 0U, 0U});
        SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID3>();
        row.ReinterpretCast<uint32_t>().SetValue(NATIVE_ROW / 4U - 1U, p.tilingData->hierarchicalSequence);
        SyncFuncStatic<HardEvent::S_MTE3, SYNC_EVENT_ID3>();
    } else {
        DataCopy(row, src, NATIVE_ROW);
    }
    SyncFuncStatic<HardEvent::MTE2_MTE3, SYNC_EVENT_ID3>();
    for (uint32_t r = 0; targets; ++r, targets >>= 1U) {
        if (!(targets & 1U)) continue;
        dst.SetGlobalBuffer(peers[rank / 16U * 16U + r] + offset);
        DataCopy(dst, row, NATIVE_ROW);
    }
}

// Only the forwarder changes. Sender QPs and the per-stripe permutation stay with the source.
__aicore__ inline uint32_t ForwardLane(uint32_t group, bool main96)
{
    if (group == 20U) return 16U;
    if (group < 16U) {
        if (!main96) return group < 5U ? group : 16U;
        // First five owners are (8 + 5*i) mod 16, their lanes are (14 + 5*i) mod 16.
        const uint32_t order = ((group - 8U) * 13U) & 15U;
        return order < 5U ? (group + 6U) & 15U : 16U;
    }
    const uint32_t order = group < 20U ? group - 11U : group - 12U;
    return main96 ? (14U + 5U * order) & 15U : order;
}

__aicore__ inline void ForwardPriority(const MoeStageCommonConfig& c, const Params& p, GM_ADDR* peers, uint32_t group)
{
    const bool main96 = NativeMain96(p.tilingData);
    const uint32_t lane = ForwardLane(group, main96);
    if (lane >= 16U || lane >= c.tokenNum) return;
    const auto& mem = p.peermemInfo;
    const uint32_t source = HierarchicalGateway(c.rankId), seq = p.tilingData->hierarchicalSequence;
    auto* end = mem.railTopkIdsRecvPtr + source / 16U * CalcRailTopkIdsSlotBytes(p.tilingData) +
                CalcRailTopkIdsSlotDataBytes(c.tokenNum, c.topK);
    RoceWaitCommit(reinterpret_cast<__gm__ int32_t*>(end) - 1, seq, source);
    // Quantization has retired. The low 20 KiB hold 16 probes and three independent DMA slots.
    LocalTensor<uint32_t> tails(TPosition::VECCALC, 0, 128U);
    GlobalTensor<uint32_t> src;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(end - 128U));
    DataCopy(tails, src, 32U);
    SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
    const uint32_t count = (c.tokenNum - lane + 15U) / 16U;
    const uint32_t rotation = main96 ? 6U : 0U;
    uint32_t pending = tails.GetValue(lane) & ((1U << count) - 1U), issued = 0;
    RoceWaitState wait;
    while (pending) {
        SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
        for (uint32_t i = 0; i < count; ++i) {
            if (!(pending & (1U << i))) continue;
            const uint32_t t = i * 16U + ((lane - rotation * i) & 15U);
            src.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(mem.relayPayloadPtr + (t + 1U) * NATIVE_ROW - 32U));
            DataCopy(tails[i * 8U], src, 8U);
        }
        SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
        for (uint32_t i = 0; i < count; ++i) {
            if (!(pending & (1U << i)) || tails.GetValue(i * 8U + 6U) != seq) continue;
            pending &= ~(1U << i);
            const uint32_t targets = tails.GetValue(i * 8U + 5U) & ~(1U << (c.rankId % 16U));
            if (!targets) continue;
            const uint32_t slot = issued % 3U;
            const auto event = static_cast<TEventID>(3U + slot);
            if (issued >= 3U) WaitFlag<HardEvent::MTE3_MTE2>(event);
            LocalTensor<uint8_t> row(TPosition::VECCALC, 512U + slot * NATIVE_ROW, NATIVE_ROW);
            const uint32_t t = i * 16U + ((lane - rotation * i) & 15U);
            PushRow(p, peers, row, c.rankId, source, t, targets);
            SetFlag<HardEvent::MTE3_MTE2>(event);
            ++issued;
        }
        if (pending) RoceCheckWait(wait, source, nullptr, RoceWaitKind::Commit, 0U, pending);
    }
    for (uint32_t i = 0; i < issued && i < 3U; ++i)
        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<TEventID>(3U + i));
    SyncFuncStatic<HardEvent::S_MTE2, SYNC_EVENT_ID2>();
}

__aicore__ inline void SendNativeLane(const MoeStageCommonConfig& c, const Params& p, GM_ADDR* peers,
                                     LocalTensor<int32_t> ids, uint32_t lane)
{
    if (lane >= c.tokenNum) return;
    const auto& mem = p.peermemInfo;
    const uint32_t host = c.rankId / 16U, paired = HierarchicalGateway(c.rankId);
    const uint32_t count = (c.tokenNum - lane + 15U) / 16U, last = count - 1U;
    const uint32_t pushed = NativeMain96(p.tilingData) ? 2U : 1U;
    uint32_t local[16], need = 0, priority = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t t = lane + 16U * i;
        uint32_t targets = 0;
        for (uint32_t k = 0; k < c.topK; ++k) {
            const uint32_t id = ids.GetValue(t * c.topK + k);
            if (id >= 32U * c.moeExpertPerRank) continue;
            const uint32_t dst = id / c.moeExpertPerRank;
            if (dst / 16U != host) need |= 1U << i;
            if (id % c.moeExpertPerRank < pushed) targets |= 1U << dst;
        }
        local[i] = ((targets & ~(1U << c.rankId)) >> (host * 16U)) & 65535U;
        const uint32_t remote = (targets >> ((1U - host) * 16U)) & 65535U;
        if (!remote) continue;
        priority |= 1U << i;
        // All 5280 data bytes are occupied. Use the last packet's spare trailer words for
        // the destination mask and row epoch. HNS orders the final 4 B fence on this SQ.
        auto* end = reinterpret_cast<__gm__ int32_t*>(mem.dispatchPacketPtr + (t + 1U) * NATIVE_ROW);
        WriteGmByPassDCache(end - 3, static_cast<int32_t>(remote));
        WriteGmByPassDCache(end - 2, static_cast<int32_t>(p.tilingData->hierarchicalSequence));
    }
    DataSyncBarrier<MemDsbT::DDR>();
    auto* roce = HierarchicalRoceScratch(p);
    for (uint32_t pass = 0; pass < 2U; ++pass) {
        const uint32_t rows = pass == 0U ? priority : need & ~priority & ~(1U << last);
        for (uint32_t i = 0; i < count; ++i) {
            if (!(rows & (1U << i))) continue;
            const uint32_t offset = (lane + 16U * i) * NATIVE_ROW;
            RocePutBytes(mem.relayPayloadPtr + offset, mem.dispatchPacketPtr + offset,
                         i == last ? NATIVE_ROW - 4U : NATIVE_ROW, paired, roce, lane + 1U);
#ifdef DEEPEP_MEGAMOE_TIMER
            p.probe->MarkNative(AscendTimerDevice::PayloadPosted);
#endif
        }
    }
    const uint32_t bytes = ((need & ~priority) & (1U << last)) ? NATIVE_ROW : 4U;
    const uint32_t offset = (lane + 16U * last + 1U) * NATIVE_ROW - bytes;
    RocePutBytes(mem.relayPayloadPtr + offset, mem.dispatchPacketPtr + offset, bytes, paired, roce, lane + 1U);
#ifdef DEEPEP_MEGAMOE_TIMER
    if (bytes == NATIVE_ROW) p.probe->MarkNative(AscendTimerDevice::PayloadPosted);
#endif
    LocalTensor<uint8_t> row(TPosition::VECCALC, p.tilingData->routeStripeUbOffset, NATIVE_ROW);
    for (uint32_t i = 0; i < count; ++i) {
        if (!local[i]) continue;
        PushRow(p, peers, row, c.rankId, c.rankId, lane + 16U * i, local[i]);
        SyncFuncStatic<HardEvent::MTE3_MTE2, SYNC_EVENT_ID3>();
    }
}

// HNS indexes SQ/CQ by (peer, qp). Only the gateway shares a peer with payload and combine.
__aicore__ inline bool NativeNoticeOwner(uint32_t job, const Params& p, uint32_t rank)
{
    return job < 32U && !(job & 1U) && job / 2U != rank % 16U && UseEarlyClosure(p.tilingData);
}

__aicore__ inline GM_ADDR LoadNativeRail(const MoeStageCommonConfig& c, const Params& p, const SendMaskConfig& cfg,
                                         SendMaskScratch& ub)
{
    auto* full = p.peermemInfo.railTopkIdsRecvPtr + HierarchicalHost(c.rankId) * cfg.railTopkIdsSlotBytes;
    GlobalTensor<int32_t> rail;
    rail.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(full));
    LoadRailTopkIdsBatch(cfg, ub, rail, 0, c.tokenNum * c.topK);
    return full;
}

__aicore__ inline void PostNativeNotice(const MoeStageCommonConfig& c, const Params& p, SendMaskScratch& ub,
                                        GM_ADDR full, uint32_t lane)
{
    const uint32_t local = c.rankId % 16U, peer = HierarchicalGateway(c.rankId) / 16U * 16U + lane;
    const uint32_t experts = c.moeExpertPerRank, items = c.tokenNum * c.topK;
    const uint32_t stride = CalcRailTopkIdsSlotDataBytes(p.tilingData->numMaxTokensPerRank, c.topK);
    const auto& mem = p.peermemInfo;
    auto* notices = mem.gatherPtr + 32U * stride;
    auto* roce = HierarchicalRoceScratch(p);
    auto packet = ub.topkIndexTensor;
    asc_vf_call<SparseRoutesVF>(reinterpret_cast<__ubuf__ uint32_t*>(ub.topkIdsTensor.GetPhyAddr()),
        reinterpret_cast<__ubuf__ int32_t*>(packet.GetPhyAddr()),
        reinterpret_cast<__ubuf__ int32_t*>(ub.sendCntAccTensor.GetPhyAddr()), items, peer * experts, experts);
    SyncFuncStatic<HardEvent::V_S, SYNC_EVENT_ID2>();
    const uint32_t hits = ub.sendCntAccTensor.GetValue(0);
    if (hits > 126U) {
        const uint32_t bytes = CalcRailTopkIdsSlotDataBytes(c.tokenNum, c.topK);
        RocePutBytes(mem.gatherPtr + c.rankId * stride, full, bytes, peer, roce, lane + 1U);
    }
    const uint32_t words = hits <= 30U || hits > 126U ? 32U : 128U;
    packet.SetValue(words - 2U, hits);
    packet.SetValue(words - 1U, static_cast<int32_t>(p.tilingData->hierarchicalSequence));
    GlobalTensor<int32_t> staging;
    auto* src = notices + (17U + lane) * 512U - words * 4U;
    staging.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(src));
    SyncFuncStatic<HardEvent::V_MTE3, SYNC_EVENT_ID2>();
    SyncFuncStatic<HardEvent::S_MTE3, SYNC_EVENT_ID2>();
    DataCopy(staging, packet, words);
    SyncFuncStatic<HardEvent::MTE3_S, SYNC_EVENT_ID2>();
    RocePutBytes(notices + (local + 1U) * 512U - words * 4U, src, words * 4U, peer, roce, lane + 1U);
#ifdef DEEPEP_MEGAMOE_TIMER
    p.probe->MarkNative(AscendTimerDevice::NoticePosted);
#endif
}

__aicore__ inline void NativeDispatch(uint32_t job, const MoeStageCommonConfig& c, const Params& p,
                                      GM_ADDR* peers, const SendMaskConfig& cfg, SendMaskScratch& ub)
{
    const uint32_t lane = HierarchicalDispatchLane(job);
    const uint32_t host = c.rankId / 16U, local = c.rankId % 16U, paired = HierarchicalGateway(c.rankId);
    if (lane < 16U) {
        const bool notice = lane != local && !UseEarlyClosure(p.tilingData);
        if (!notice && lane >= c.tokenNum) return;
        auto* full = LoadNativeRail(c, p, cfg, ub);
        if (notice) PostNativeNotice(c, p, ub, full, lane);
        SyncFuncStatic<HardEvent::MTE2_S, SYNC_EVENT_ID2>();
        SendNativeLane(c, p, peers, ub.topkIdsTensor, lane);
        if (notice) RoceFinishOutstanding((1U - host) * 16U + lane, HierarchicalRoceScratch(p), lane + 1U);
        return;
    }
    const uint32_t experts = c.moeExpertPerRank, items = c.tokenNum * c.topK;
    const uint32_t bytes = CalcRailTopkIdsSlotDataBytes(c.tokenNum, c.topK);
    const uint32_t stride = CalcRailTopkIdsSlotDataBytes(p.tilingData->numMaxTokensPerRank, c.topK);
    const auto& mem = p.peermemInfo;
    auto* full = mem.railTopkIdsRecvPtr + host * cfg.railTopkIdsSlotBytes;
    auto* notices = mem.gatherPtr + 32U * stride;  // 16 incoming + 16 stable SQ sources
    const uint32_t seq = p.tilingData->hierarchicalSequence;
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
    // The notice and full-table sources are stable GM. Overlap SQ retirement with local relay.
    if (NativeNoticeOwner(job, p, c.rankId))
        RoceFinishOutstanding((1U - host) * 16U + job / 2U, HierarchicalRoceScratch(p), job / 2U + 1U);
}
