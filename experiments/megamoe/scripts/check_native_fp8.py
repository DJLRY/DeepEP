"""Two-host EP32 FP8 validation. Use PTP-synchronized hosts for performance runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from check_ep32_replay import DeviceCase, StoreGroup, SymmBuffer, WORLD, _extension, golden, prepare_bank
from deep_ep_experimental.megamoe import renew_ep32_epoch
from deep_ep_experimental.megamoe.performance import read_kernel_samples
from deep_ep_experimental.megamoe.reference import error_metrics, make_weights, native_stair
from deep_ep_experimental.megamoe.timer.protocol import (
    COUNTERS_PER_CORE, DYNAMIC_NAMES, FIXED_NAMES, MAX_DYNAMIC_ITER, WAVE_ID_OFFSET, WAVE_ID_PER_CORE,
)

BATCHES = {416: (6, 24, 48, 72, 95, 96, 97, 120, 127, 144, 256), 128: (5, 20, 40, 60, 80, 96, 100, 120, 127, 256)}


def samples(e, batches, dense, sweep=True):
    for bs in batches:
        for mode in ("dense", "scatter"):
            if not sweep or bs in BATCHES[e] or dense == (mode == "dense"):
                yield bs, mode
        if bs == 96:
            for mode in ("same", "different", "m32", "m33", "m48", "m49", "m64", "m65", "mixed", "local"):
                yield bs, mode


def config(e):
    model = dict(num_experts=e, num_topk=6 if e == 416 else 3, hidden=5120, intermediate_hidden=2304,
                 num_shared_experts=1, ranks_per_node=16)
    return dict(model=model, seed=20261029, shared_fixture="native-fp8", shared_dtype="fp8", activation_clamp=10)


def fixture(e, rank, bs, mode="dense", prefix=None):
    x, sf, ids, coeff = (native_stair(rank, bs, e == 128) if prefix is None else
                         (a[:bs].copy() for a in prefix))
    local = e // WORLD
    if mode in ("mixed", "local"):
        ids[:] = (rank if mode == "local" else rank ^ 16) * local + np.arange(ids.shape[1])
    elif mode.startswith("m") or mode in ("same", "different"):
        # One remote source per destination, with a known E0 count on every rank.
        peer = rank ^ 16
        ids[:] = peer * local + np.arange(1, ids.shape[1] + 1)
        count = int(mode[1:]) if mode.startswith("m") else bs
        ids[:count, 0] = peer * local
        if mode in ("same", "different"):
            ids[:, 1] = (peer ^ int(mode == "different")) * local + 1
    if mode == "hot":
        ids[:] = np.arange(ids.shape[1])
    if mode == "scatter":
        x = x[::-1].copy()
        sf = sf[::-1].copy()
        coeff[:, ::2] *= -1
    masked = ids.copy()
    if mode == "empty" or (mode == "scatter" and rank == 0):
        masked.fill(-1)
    elif mode == "scatter":
        masked.ravel()[1::3] = -1
    elif mode == "mixed":
        for i, count in enumerate((32, 33, 0, 48, 49, 0)[:ids.shape[1]]):
            masked[count:, i] = -1
    elif mode == "swap":
        masked += (ids % local == 0).astype(np.int32) - (ids % local == 1)
    return (x, sf, masked, coeff), (x, sf, ids, np.where(masked < 0, 0, coeff))


def install(buf, sample):
    for dst, src in zip((buf.x.view(torch.uint8), buf.x_sf.view(torch.uint8), buf.topk_idx, buf.topk_weights), sample):
        dst[:len(src)].copy_(torch.from_numpy(src))


def swap(owner):
    before = owner._addresses(), owner._tables[True].data_ptr()
    layout = "n256" if getattr(owner, "native_n256", False) else "fused"
    for w, s in owner.expert_views(layout=layout):
        for slots in (w, s):
            a, b = (t.view(torch.uint8) for t in slots[:2])
            tmp = a.clone()
            a.copy_(b)
            b.copy_(tmp)
    owner.commit_prepared_update()
    assert before == (owner._addresses(), owner._tables[True].data_ptr())


def capture(stream, run):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        run()
    return graph


def memory(log, label):
    torch.npu.synchronize()
    log[label] = [torch.npu.memory_allocated(), torch.npu.memory_reserved(), torch.npu.max_memory_allocated()]


def native_hits(timer):
    names = ("up_ub", "up_gm", "down_gm", "senders", "forwarders", "helper_slices", "local_first",
             "w4_contiguous", "w4_pitched", "input_barriers", "scale_windows", "scale_bytes")
    start = 2 * (len(FIXED_NAMES) + len(DYNAMIC_NAMES) * MAX_DYNAMIC_ITER)
    cores = timer[:84 * COUNTERS_PER_CORE].view(84, -1)
    result = dict(zip(names, cores[:, start:start + len(names)].cpu().numpy().sum(0).tolist()))
    waves = timer[WAVE_ID_OFFSET:].view(-1, WAVE_ID_PER_CORE)
    extra = waves[:84, start // 2:].cpu().numpy().copy().view("<u4")
    counters = ("regular_windows", "code_bytes", "read_bytes", "panel_tiles", "no_panel", "unsupported_tile")
    result.update(zip(counters, extra[:, :6].sum(0).tolist()))
    # Device cycles relative to this rank's first core. A post is not a receive completion.
    origin = int(cores[:, 0].cpu().numpy().min()) & 0xffffffff
    events = ("reset", "broadcast", "notice_post", "payload_post", "tails_seen", "counts_ready")
    result["cycles"] = {name: {int(i): (int(col[i]) - origin) & 0xffffffff for i in np.flatnonzero(col)}
                        for name, col in zip(events, extra[:, 6:].T)}
    return result


def check_panels(hits, rows, mode="dense"):
    if rows.max() > 256:
        return  # One expert may span multiple scheduled problems.
    active = np.count_nonzero(rows)
    raw = mode == "fallback"
    compact = (rows >= 33) & (rows <= 48) & (not raw)
    eligible = np.count_nonzero(compact)
    regular = active - eligible
    wide = mode == "wide"  # Only the first expert's up projection is widened.
    extra = 18 * 20 * 512 if wide else 0
    assert hits["up_ub"] + hits["up_gm"] == 18 * eligible and hits["down_gm"] == 20 * eligible, hits
    assert hits["scale_windows"] == 56 * eligible, hits
    assert hits["scale_bytes"] == 276480 * eligible + (extra if compact[0] else 0), hits
    assert hits["w4_contiguous"] == 1080 * regular and not hits["w4_pitched"], hits
    assert hits["no_panel"] == 38 * regular * raw and not hits["unsupported_tile"], hits
    assert hits["panel_tiles"] == 38 * regular * (not raw), hits
    windows = 280 * regular + 260 * np.count_nonzero(rows > 128)
    assert hits["regular_windows"] == (0 if raw else windows), hits
    total = 276480 * regular + (0 if compact[0] else extra)
    assert hits["read_bytes"] == hits["code_bytes"] == (0 if raw else total), hits


def change_panel(cases, mode, saved):
    # E0 first gate block has the same fused scale order on both arms.
    for native, ref in cases.values():
        for owner in (native.routed, ref.routed):
            sf = owner.expert_views(0, layout="fused")["l1"][1][:128].view(torch.uint8)
            if mode == "wide":
                saved[id(owner)] = sf.clone(), owner._addresses(), owner._tables[True].data_ptr()
            original, addresses, table = saved[id(owner)]
            if mode == "repack":
                sf.copy_(original)
            else:
                sf.fill_(112 if mode == "wide" else 95)
            owner.refresh_gmm1([0], source_layout="fused")
            assert (addresses, table) == (owner._addresses(), owner._tables[True].data_ptr())
        w = native.routed
        assert w._tables[True][6, 0].item() == (0 if mode == "fallback" else w._panels.data_ptr())
        assert w._panels[0, 1].item() == int(mode == "repack")


def check(args, group, buffers, cases, log, stream, timer):
    rank, graphs = group.rank(), {}
    for e, (native, ref) in cases.items():
        full = native_stair(rank, 256, e == 128) if args.sweep else None
        for dtype in (torch.int32, torch.int64):
            ids = native.buf.topk_idx.to(dtype)
            native.buf.topk_idx = ids
            ref.buf.topk_idx = ref.buf.topk_idx.to(dtype)
            for bs, mode in samples(e, args.batches[e], dtype == torch.int32, args.sweep):
                key = log["pending"] = f"{e}/{dtype}/{bs}/{mode}"
                prefix = full if bs not in BATCHES[e] else None
                sample, baseline = fixture(e, rank, bs, mode, prefix)
                stats = native.expected_counts(sample[2])
                report = log[key] = dict(source_bs=bs if prefix is None else 256, rows=stats.tolist(),
                                         ids=golden.digest(sample[2]), inputs=golden.digest(*sample))
                install(native.buf, sample)
                install(ref.buf, baseline)
                ref.forward(bs, stats=False)
                native.counts.fill_(7)
                native.y[:bs].fill_(float("nan"))
                native.forward(bs, timer=timer)
                actual = native.y[:bs].float().cpu().numpy()
                expected = ref.y[:bs].float().cpu().numpy()
                np.testing.assert_array_equal(native.counts.cpu().numpy(), stats + 7)
                variant = native.buf._plan.ep32_variant
                assert "fp8_" in variant and "_n256" in variant and "_acc" in variant
                assert ("_i64" in variant) == (dtype == torch.int64)
                report.update(variant=variant,
                              output=golden.digest((actual.view(np.uint32) >> 16).astype("<u2")),
                              different=int((actual.view(np.uint32) != expected.view(np.uint32)).sum()),
                              **error_metrics(actual, expected))
                if timer is not None:
                    hits = report["hits"] = native_hits(timer)
                    check_panels(hits, stats)
                    events = hits["cycles"]
                    assert len(events["reset"]) == 16 and len(events["broadcast"]) == 1, report
                    assert set(events["notice_post"]) == {3 * i + 1 for i in range(16) if i != rank % 16}, report
                    assert not hits["input_barriers"] and hits["senders"] == min(bs, 16), report
                    if e == 416 and bs == 96:
                        assert hits["forwarders"] == 16, report
                        if mode == "dense":
                            assert hits["helper_slices"] == 8, report
                other = log.get(f"{e}/{torch.int32}/{bs}/{mode}")
                if dtype == torch.int64 and other:
                    assert other["output"] == report["output"], report
                if args.golden and mode == "dense":
                    spec = golden.contract(config(e), WORLD, report["source_bs"], "fp8", "stair", 0)
                    cpu, counts, _ = golden.load(args.golden, spec, rank)
                    if prefix is None:
                        np.testing.assert_array_equal(counts, stats)
                    cpu = cpu[:bs]
                    report["cpu"] = error_metrics(actual, cpu)
                    report["mixed"] = float(np.max(np.abs(actual - cpu) / np.maximum(1, np.abs(cpu))))
                    assert report["mixed"] <= 0.1, report
                assert report["finite"] and not report["different"], report
                if mode == "dense" and timer is None and prefix is None:
                    # Instantiate the no-stats JIT variant for both ID widths, outside capture.
                    log["pending"] = key + "/no_stats"
                    native.y[:bs].fill_(float("nan"))
                    native.forward(bs, stats=False)
                    assert torch.equal(native.y[:bs].view(torch.int16), ref.y[:bs].view(torch.int16)), key
                    report["no_stats"] = native.buf._plan.ep32_variant
                    assert report["no_stats"] == variant.removesuffix("_acc") and "_acc" not in report["no_stats"]
                log["last_pass"] = log.pop("pending")
            # Retain each captured input address, including both ID widths.
            for bs in args.graph_batches:
                log["pending"] = f"capture/{e}/{dtype}/{bs}"
                install(native.buf, fixture(e, rank, bs)[0])
                native.counts.zero_()
                native.forward(bs)
                stream.synchronize()
                graphs[e, dtype, bs] = ids, capture(stream, lambda: native.forward(bs))
                log["last_pass"] = log.pop("pending")
    memory(log, "captured")
    saved = {}
    panel_modes = ("wide", "fallback", "repack")
    for mode in ("dense", "scatter", "empty", "hot", "swap", "restore", *panel_modes):
        if mode in ("empty", "restore"):
            renew_ep32_epoch(*buffers)
        if mode in ("swap", "restore"):
            for native, _ in cases.values():
                swap(native.routed)
        if mode in panel_modes:
            change_panel(cases, mode, saved)
        for (e, dtype, bs), (ids, graph) in graphs.items():
            native, ref = cases[e]
            key = log["pending"] = f"graph/{e}/{dtype}/{bs}/{mode}"
            ref.buf.topk_idx = ref.buf.topk_idx.to(dtype)
            native.buf.topk_idx = ids
            sample, baseline = fixture(e, rank, bs, "m33" if mode in panel_modes else mode)
            install(native.buf, sample)
            install(ref.buf, baseline)
            ref.forward(bs, stats=False)
            native.counts.fill_(9)
            stats = native.expected_counts(sample[2])
            for repeat in (1, 2):
                native.y[:bs].fill_(float("nan"))
                graph.replay()
                np.testing.assert_array_equal(native.counts.cpu().numpy(), 9 + repeat * stats)
                assert torch.isfinite(native.y[:bs]).all() and torch.equal(
                    native.y[:bs].view(torch.int16), ref.y[:bs].view(torch.int16)), (key, repeat)
                log[key] = repeat
            if timer is not None and mode in panel_modes and dtype == torch.int32:
                native.forward(bs, timer=timer)
                hits = log[key + "/panels"] = native_hits(timer)
                check_panels(hits, stats, mode)
                assert torch.equal(native.y[:bs].view(torch.int16), ref.y[:bs].view(torch.int16)), key
            log["last_pass"] = log.pop("pending")
    memory(log, "updated")
    graph.replay()  # destroy must wait for the last queued replay


def aligned_prefix(ranks):
    errors = np.abs([r["error_us"] for r in ranks]).max(axis=0)
    late = np.flatnonzero(errors > 20)
    stop = int(late[0]) if late.size else len(errors)
    return np.max([r["us"] for r in ranks], axis=0)[:stop].tolist()


def profile(group, banks, bs, stream, path):
    import torch_npu

    gate = _extension()._ep32_gate
    ticks = torch.zeros((160, 2), device="npu", dtype=torch.int64)
    install(banks[0].buf, fixture(banks[0].buf.num_experts, group.rank(), bs)[0])
    gate(ticks[0])
    for i in range(80):
        banks[i % 40].forward(bs, stats=False)
    stream.synchronize()

    maxima, accepted, slow_ranks = [], [], []
    for attempt in range(3):
        first = len(maxima)
        directory = path / f"bs{bs}-{attempt}"
        directory.mkdir(parents=True, exist_ok=False)
        prof = torch_npu.profiler
        with prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
                          on_trace_ready=prof.tensorboard_trace_handler(str(directory))) as session:
            ticks.zero_()
            stream.synchronize()
            calibration = []
            for _ in range(12):
                start = time.time_ns()
                gate(ticks[0])
                stream.synchronize()
                end = time.time_ns()
                calibration.append((end - start, ticks[0, 1].item() - (start + end) // 2))
            rtt, offset = min(calibration)
            start = max(group.all_gather(time.time_ns(), "deadline")) + 300_000_000
            targets = start + offset + np.arange(160 - first, dtype=np.int64) * 1_500_000
            ticks[first:, 0].copy_(torch.from_numpy(targets))
            for i in range(first, 160):
                gate(ticks[i])
                banks[i % 40].forward(bs, stats=False)
            stream.synchronize()
            session.step()
        trace = read_kernel_samples(directory, 160 - first, gate_calibration=len(calibration))
        variant = banks[0].buf._plan.ep32_variant
        signatures = {(s["stream_id"], s["device_id"], s["name"]) for s in trace}
        symbol = "mega_moe_jit" if variant == "mega_moe_ep32" else variant
        if len(signatures) != 1 or not trace[0]["stream_id"] or symbol not in trace[0]["name"]:
            raise RuntimeError(f"Expected one stream running {variant}, got {signatures}")
        raw = dict(us=[s["duration_us"] for s in trace], rtt_ns=rtt, offset_ns=offset, bound_ns=rtt / 2,
                   gate_gap_us=[s["gate_gap_us"] for s in trace], device=trace[0]["device_id"],
                   start_ns=start, first=first, stream=trace[0]["stream_id"], kernel=trace[0]["name"],
                   error_us=((ticks[first:, 1].cpu().numpy() - targets) / 1000).tolist())
        (directory / "raw.json").write_text(json.dumps(raw))
        # Keep any slow kernel released on time. Resume from the first late gate, including its layer index.
        ranks = group.all_gather(raw, "samples")
        prefix = aligned_prefix(ranks)
        slow_ranks.extend(np.argmax([r["us"] for r in ranks], axis=0)[:len(prefix)].tolist())
        accepted.append(len(prefix))
        maxima.extend(prefix)
        if len(maxima) == 160:
            times = np.asarray(maxima)
            last = banks[-1].y[:bs]
            assert torch.isfinite(last).all() and torch.equal(last.view(torch.int16), banks[0].y[:bs].view(torch.int16))
            return dict(us=maxima, mean=float(times.mean()), p50=float(np.median(times)),
                        p95=float(np.percentile(times, 95)), maximum=max(maxima), slowest=int(times.argmax()),
                        output=golden.digest(last.view(torch.int16).cpu().numpy()), slow_ranks=slow_ranks,
                        means80=times.reshape(2, 80).mean(axis=1).tolist(),
                        means40=times.reshape(4, 40).mean(axis=1).tolist(), accepted=accepted,
                        over_ms=np.flatnonzero(times > 1000).tolist(), over_sec=np.flatnonzero(times > 1e6).tolist())
    raise RuntimeError(f"Only {len(maxima)} aligned rounds, inspect raw.json and host PTP")


def storage_ranges(owner):
    tensors = [t for record in owner._records for pair in record for t in pair]
    tensors.extend(owner._tables.values())
    if owner.use_routed_n256:
        tensors.append(owner._panels)
    # A fused-only record may reference the same W1 twice within one bank.
    return {(s.data_ptr(), s.data_ptr() + s.nbytes()) for s in (t.untyped_storage() for t in tensors)}


def run(args, group):
    assert group.size() == WORLD
    rank = group.rank()
    path = args.out / f"rank{rank}"
    path.mkdir(parents=True, exist_ok=False)
    import deep_ep
    import deep_ep_experimental.megamoe as megamoe
    from deep_ep._native import require_native

    modules = (deep_ep, require_native("MegaMoE"), megamoe, _extension())
    paths = {m.__name__: str(Path(m.__file__).resolve()) for m in modules}
    if args.install_root and any(not Path(p).is_relative_to(args.install_root.resolve()) for p in paths.values()):
        raise RuntimeError(f"Modules outside {args.install_root}: {paths}")
    log = dict(torch=torch.__version__, rank=rank, arm=args.arm, host=os.uname().nodename,
               capacity=args.capacity, modules=paths)
    header = Path(deep_ep.__file__).parent / "_kernel_src/megamoe/mte/kernels/mega_moe/catlass_gmm/block_prologue_a8w4.hpp"
    if header.is_file():
        log["prologue_sha256"] = hashlib.sha256(header.read_bytes()).hexdigest()
    buffers, cases, timer = [], {}, None

    def buffer(e, ordinary=False):
        buf = SymmBuffer(group, **config(e)["model"], num_max_tokens_per_rank=args.capacity,
                         base=buffers[0] if buffers else None)
        buffers.append(buf)
        assert buf._backend_name == "ep32" and buf._plan.native_enabled
        if ordinary:
            buf._plan._ep32_reference_only()
        return buf

    try:
        caller = torch.npu.Stream()
        for e in args.batches:
            buf = buffer(e, args.arm == "ordinary")
            ref = buffer(e, True) if args.mode == "check" else None
            stream = caller if buf._capture_on_caller and ref else buf._runtime.stream
            log.update(caller=buf._capture_on_caller, symmetric=buf.num_bytes)
            log[f"workspace/{e}"] = buf._plan.workspace_bytes
            with torch.npu.stream(stream):
                memory(log, f"before/{e}")
                raw = make_weights(e // WORLD, 5120, 2304, 20261029 + rank)
                shared = make_weights(1, 5120, 2304, 20361029, native_fp8=True)
                banks, seen, ranges = [], set(), []
                for i in range(1 if ref else 40):
                    r, rh = prepare_bank(raw, False, torch, tiled=args.arm == "native")
                    s, sh = prepare_bank(shared, True, torch)
                    if i == 0:
                        hashes = rh + sh
                    assert rh + sh == hashes
                    banks.append(DeviceCase(buf, config(e), "fp8", group, r, s))
                    for owner in (r, s):
                        ranges.extend(storage_ranges(owner))
                        table = owner._tables[True].cpu().numpy()
                        if owner.use_routed_n256:
                            np.testing.assert_array_equal(table[:2], table[4:6])
                            assert table[6, 0] == owner._panels.data_ptr()
                        slots = set(table[:4].ravel())
                        assert len(slots) == 4 * owner.count and not slots.intersection(seen)
                        seen.update(slots)
                ranges.sort()
                assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:]))
                log[f"weights/{e}"] = dict(hashes=hashes, banks=len(banks), slots=len(seen),
                                           storage_bytes=sum(end - start for start, end in ranges),
                                           panels=r._panels.numel() if r.use_routed_n256 else 0)
                memory(log, f"prepared/{e}")
                if ref:
                    plain, _ = prepare_bank(raw, False, torch)
                    cases[e] = banks[0], DeviceCase(ref, config(e), "fp8", group, plain, s)
                    bs = args.graph_batches[0]
                    log["pending"] = f"view/{e}/{bs}"
                    small = SymmBuffer(group, **config(e)["model"], num_max_tokens_per_rank=bs, base=buffers[0])
                    sample = fixture(e, rank, bs, "local")[0]
                    install(small, sample)
                    install(buf, sample)
                    case = DeviceCase(small, config(e), "fp8", group, plain, s)
                    case.counts = torch.zeros(plain.count + 1, device="npu", dtype=torch.int32)[1:]
                    if buf.timer_enabled and timer is None:
                        timer = buf.allocate_timer()
                    case.forward(bs, timer=timer)
                    if timer is not None:
                        hits = log[f"plain/{e}/{bs}"] = native_hits(timer)
                        # Local-only routes give each of the first TopK experts one full BS slice.
                        assert hits["w4_pitched"] == (18 * 40 + 20 * 18) * sample[2].shape[1], hits
                    banks[0].forward(bs, stats=False)
                    assert torch.equal(case.y[:bs].view(torch.int16), banks[0].y[:bs].view(torch.int16))
                    np.testing.assert_array_equal(case.counts.cpu().numpy(), case.expected_counts(sample[2]))
                    small.destroy()
                    log["last_pass"] = log.pop("pending")
                    if getattr(r, "native_n256", False):
                        before = r._addresses(), r._table.data_ptr()
                        r.update(*plain.expert_views(layout="planar"), input_layout="planar_nz")
                        first = [(w[:1], sf[:1]) for w, sf in plain.expert_views(layout="fused")]
                        r.update_experts([0], *first, input_layout="prepared")
                        r.refresh_gmm1([0], source_layout="n256")
                        assert before == (r._addresses(), r._table.data_ptr())
                        assert r._table[6, 0].item() == r._panels.data_ptr()
                del raw, shared
                memory(log, f"released/{e}")
                if not ref:
                    assert not buf.timer_enabled
                    buf.topk_idx = buf.topk_idx.int()
                    for bs in args.batches[e]:
                        result = profile(group, banks, bs, stream, path / str(e))
                        variant = buf._plan.ep32_variant
                        assert ("fp8_" in variant) == (args.arm != "ordinary")
                        assert ("_n256" in variant) == (args.arm == "native")
                        sample = fixture(e, rank, bs)[0]
                        log[f"{e}/{bs}"] = dict(result, variant=variant, ids=golden.digest(sample[2]),
                                                inputs=golden.digest(*sample))
                        if rank == 0:
                            print(e, bs, {k: v for k, v in result.items() if k != "us"}, flush=True)
        if cases:
            with torch.npu.stream(stream):
                check(args, group, buffers, cases, log, stream, timer)
        for buf in reversed(buffers):
            buf.destroy()
    finally:
        (path / "report.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "golden", "perf"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--golden", type=Path)
    parser.add_argument("--install-root", type=Path)
    parser.add_argument("--model", choices=("main", "draft", "both"), default="both")
    parser.add_argument("--arm", choices=("native", "ordinary", "plain"), default="native")
    parser.add_argument("--capacity", type=int, default=256)
    parser.add_argument("--bs", type=int, nargs="+")
    parser.add_argument("--graph-bs", type=int, nargs="+")
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    models = {"main": [416], "draft": [128], "both": [416, 128]}[args.model]
    if args.sweep and (args.bs or args.capacity != 256):
        parser.error("--sweep requires capacity 256 and selects all batches")
    if not 1 <= args.capacity <= 256:
        parser.error("capacity must be in [1, 256]")
    default_graph = args.bs[:1] if args.bs else [min(96, args.capacity)]
    args.graph_batches = args.graph_bs or ([24, 60, 96] if args.sweep else default_graph)
    if any(not 1 <= bs <= args.capacity for bs in (args.bs or []) + args.graph_batches):
        parser.error("batch size outside requested capacity")
    args.batches = {e: range(1, 257) if args.sweep else
                    args.bs or [b for b in BATCHES[e] if b <= args.capacity] or [args.capacity] for e in models}
    if args.mode == "golden":
        for e in models:
            for bs in BATCHES[e] if args.sweep else args.batches[e]:
                golden.prepare(config(e), WORLD, bs, range(WORLD), args.out, input_kind="fp8", routing="stair")
    else:
        if args.mode == "check" and args.arm != "native":
            parser.error("check compares native to ordinary automatically")
        import torch
        import torch_npu  # noqa: F401

        torch.set_num_threads(1)
        torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
        group = StoreGroup.from_env()
        try:
            run(args, group)
        except BaseException as exc:
            group.abort(str(exc))
            raise
