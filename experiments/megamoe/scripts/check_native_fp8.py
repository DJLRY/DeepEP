"""Two-host EP32 FP8 validation. Use PTP-synchronized hosts for performance runs."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from check_ep32_replay import DeviceCase, StoreGroup, SymmBuffer, WORLD, _extension, golden, prepare_bank
from deep_ep_experimental.megamoe import renew_ep32_epoch
from deep_ep_experimental.megamoe.performance import read_kernel_samples
from deep_ep_experimental.megamoe.reference import error_metrics, make_weights, native_stair

BATCHES = {416: (6, 24, 48, 72, 96, 120, 144), 128: (5, 20, 40, 60, 80, 100, 120)}


def config(e):
    model = dict(num_experts=e, num_topk=6 if e == 416 else 3, hidden=5120, intermediate_hidden=2304,
                 num_shared_experts=1, ranks_per_node=16)
    return dict(model=model, seed=20261029, shared_fixture="native-fp8", shared_dtype="fp8", activation_clamp=10)


def fixture(e, rank, bs, mode="dense"):
    x, sf, ids, coeff = native_stair(rank, bs, e == 128)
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
    elif mode == "swap":
        local = e // WORLD
        masked += (ids % local == 0).astype(np.int32) - (ids % local == 1)
    return (x, sf, masked, coeff), (x, sf, ids, np.where(masked < 0, 0, coeff))


def install(buf, sample):
    for dst, src in zip((buf.x.view(torch.uint8), buf.x_sf.view(torch.uint8), buf.topk_idx, buf.topk_weights), sample):
        dst[:len(src)].copy_(torch.from_numpy(src))


def swap(owner):
    before = owner._addresses(), owner._tables[True].data_ptr()
    for w, s in owner.expert_views():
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


def check(args, group, buffers, cases, log, stream):
    rank, graphs = group.rank(), {}
    for e, (native, ref) in cases.items():
        for dtype in (torch.int32, torch.int64):
            ids = native.buf.topk_idx.to(dtype)
            native.buf.topk_idx = ids
            ref.buf.topk_idx = ref.buf.topk_idx.to(dtype)
            for bs in args.batches[e]:
                sample, baseline = fixture(e, rank, bs)
                install(native.buf, sample)
                install(ref.buf, baseline)
                ref.forward(bs, stats=False)
                native.counts.fill_(7)
                native.y[:bs].fill_(float("nan"))
                native.forward(bs)
                actual = native.y[:bs].float().cpu().numpy()
                expected = ref.y[:bs].float().cpu().numpy()
                stats = native.expected_counts(sample[2])
                np.testing.assert_array_equal(native.counts.cpu().numpy(), stats + 7)
                variant = native.buf._plan.ep32_variant
                assert "fp8_" in variant and "_n256" in variant and ("_i64" in variant) == (dtype == torch.int64)
                report = dict(variant=variant, ids=golden.digest(sample[2]), inputs=golden.digest(*sample),
                              output=golden.digest((actual.view(np.uint32) >> 16).astype("<u2")),
                              different=int((actual.view(np.uint32) != expected.view(np.uint32)).sum()),
                              **error_metrics(actual, expected))
                log[f"{e}/{dtype}/{bs}"] = report
                if args.golden:
                    spec = golden.contract(config(e), WORLD, bs, "fp8", "stair", 0)
                    cpu, counts, _ = golden.load(args.golden, spec, rank)
                    np.testing.assert_array_equal(counts, stats)
                    report["cpu"] = error_metrics(actual, cpu)
                    report["mixed"] = float(np.max(np.abs(actual - cpu) / np.maximum(1, np.abs(cpu))))
                    assert report["mixed"] <= 0.1, report
                assert report["finite"] and not report["different"], report
            # Retain each captured input address, including both ID widths.
            graphs[e, dtype] = ids, capture(stream, lambda: native.forward(bs))
    memory(log, "captured")
    for mode in ("dense", "scatter", "empty", "hot", "swap", "restore"):
        if mode in ("empty", "restore"):
            renew_ep32_epoch(*buffers)
        if mode in ("swap", "restore"):
            for native, _ in cases.values():
                swap(native.routed)
        for (e, dtype), (ids, graph) in graphs.items():
            native, ref = cases[e]
            bs = args.batches[e][-1]
            native.buf.topk_idx = ids
            sample, baseline = fixture(e, rank, bs, mode)
            install(native.buf, sample)
            install(ref.buf, baseline)
            ref.forward(bs, stats=False)
            native.counts.fill_(9)
            native.y[:bs].fill_(float("nan"))
            graph.replay()
            graph.replay()
            np.testing.assert_array_equal(native.counts.cpu().numpy(), 9 + 2 * native.expected_counts(sample[2]))
            assert torch.equal(native.y[:bs].view(torch.int16), ref.y[:bs].view(torch.int16)), (mode, e, dtype)
            log[f"graph/{e}/{dtype}/{mode}"] = True
    memory(log, "updated")
    graph.replay()  # destroy must wait for the last queued replay


def aligned_maxima(batches):
    result = np.full(160, np.nan)
    for ranks in batches:
        errors = np.abs([r["error_us"] for r in ranks]).max(axis=0)
        valid = np.isnan(result) & (errors <= 20)
        # A late *following* release never invalidates a slow round that began on time.
        result[valid] = np.max([r["us"] for r in ranks], axis=0)[valid]
    return result


def profile(group, banks, bs, stream, path):
    import torch_npu

    gate = _extension()._ep32_gate
    ticks = torch.zeros((160, 2), device="npu", dtype=torch.int64)
    install(banks[0].buf, fixture(banks[0].buf.num_experts, group.rank(), bs)[0])
    gate(ticks[0])
    for i in range(80):
        banks[i % 40].forward(bs, stats=False)
    stream.synchronize()

    def batch():
        for i in range(160):
            gate(ticks[i])
            banks[i % 40].forward(bs, stats=False)

    graph = capture(stream, batch)
    batches = []
    for attempt in range(3):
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
            targets = start + offset + np.arange(160, dtype=np.int64) * 1_000_000
            ticks[:, 0].copy_(torch.from_numpy(targets))
            graph.replay()
            stream.synchronize()
            session.step()
        samples = sorted(read_kernel_samples(directory, 160), key=lambda row: row["start_us"])
        raw = dict(us=[s["duration_us"] for s in samples], rtt_ns=rtt, offset=offset, start=start,
                   error_us=((ticks[:, 1].cpu().numpy() - targets) / 1000).tolist())
        (directory / "raw.json").write_text(json.dumps(raw))
        batches.append(group.all_gather(raw, "samples"))
        maxima = aligned_maxima(batches)
        if np.isfinite(maxima).all():
            return dict(us=maxima.tolist(), mean=float(maxima.mean()), p95=float(np.percentile(maxima, 95)),
                        maximum=float(maxima.max()), over_ms=int((maxima > 1000).sum()),
                        over_sec=int((maxima > 1e6).sum()), attempts=len(batches))
    raise RuntimeError(f"Only {np.isfinite(maxima).sum()} aligned rounds, inspect raw.json and host PTP")


def run(args, group):
    assert group.size() == WORLD
    rank = group.rank()
    path = args.out / f"rank{rank}"
    path.mkdir(parents=True, exist_ok=False)
    log = dict(torch=torch.__version__, rank=rank, arm=args.arm, host=os.uname().nodename)
    buffers, cases = [], {}

    def buffer(e, ordinary=False):
        buf = SymmBuffer(group, **config(e)["model"], num_max_tokens_per_rank=256, base=buffers[0] if buffers else None)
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
                banks, seen = [], set()
                for i in range(1 if ref else 40):
                    r, rh = prepare_bank(raw, False, torch, tiled=args.arm == "native")
                    s, sh = prepare_bank(shared, True, torch)
                    banks.append(DeviceCase(buf, config(e), "fp8", group, r, s))
                    for owner in (r, s):
                        table = owner._tables[True].cpu().numpy()
                        if owner.use_routed_n256:
                            np.testing.assert_array_equal(table[:2], table[4:6])
                            assert table[6, 0] == owner._panels.data_ptr()
                        slots = set(table[:4].ravel())
                        assert len(slots) == 4 * owner.count and not slots.intersection(seen)
                        seen.update(slots)
                log[f"weights/{e}"] = dict(hashes=rh + sh, banks=len(banks), slots=len(seen),
                                           panels=r._panels.numel() if r.use_routed_n256 else 0)
                memory(log, f"prepared/{e}")
                if ref:
                    plain, _ = prepare_bank(raw, False, torch)
                    cases[e] = banks[0], DeviceCase(ref, config(e), "fp8", group, plain, s)
                    small = SymmBuffer(group, **config(e)["model"], num_max_tokens_per_rank=96, base=buffers[0])
                    sample = fixture(e, rank, 96)[0]
                    install(small, sample)
                    install(buf, sample)
                    case = DeviceCase(small, config(e), "fp8", group, plain, s)
                    case.counts = torch.zeros(plain.count + 1, device="npu", dtype=torch.int32)[1:]
                    case.forward(96)
                    banks[0].forward(96, stats=False)
                    assert torch.equal(case.y.view(torch.int16), banks[0].y[:96].view(torch.int16))
                    np.testing.assert_array_equal(case.counts.cpu().numpy(), case.expected_counts(sample[2]))
                    small.destroy()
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
                check(args, group, buffers, cases, log, stream)
        for buf in reversed(buffers):
            buf.destroy()
    finally:
        (path / "report.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "golden", "perf"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--golden", type=Path)
    parser.add_argument("--model", choices=("main", "draft", "both"), default="both")
    parser.add_argument("--arm", choices=("native", "ordinary", "plain"), default="native")
    parser.add_argument("--bs", type=int, nargs="+")
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    models = {"main": [416], "draft": [128], "both": [416, 128]}[args.model]
    args.batches = {e: list(range(1, 257)) if args.sweep else args.bs or BATCHES[e] for e in models}
    if args.mode == "golden":
        for e in models:
            for bs in args.batches[e]:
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
