"""Hardware-independent byte layout, EPLB and collective lifetime checks."""
import hashlib
from threading import RLock
from types import SimpleNamespace

import numpy as np
import pytest

from deep_ep_experimental.megamoe import api, weights as w
from deep_ep_experimental.megamoe.reference import native_stair
from deep_ep_experimental.megamoe.validation import check_routing


def test_stair():
    digests = [hashlib.sha256(native_stair(r, 96)[2].astype("<i4").tobytes()).digest() for r in range(32)]
    assert hashlib.sha256(b"".join(digests)).hexdigest() == "e235da8aea4b45e8d6d10401afc9b8b01e16d53254ea918b44242786b6f35fc1"
    x, scale, ids, weights = native_stair(17, 5, True)
    assert x.shape == (5, 5120) and scale.shape == (5, 160)
    assert ids.shape == (5, 3) and (ids < 128).all()
    np.testing.assert_allclose(weights.sum(1), 1.5, rtol=2e-7)
    check_routing([[-1, -1, -1]], [[7, -1, 2]], 128, 3, allow_mask=True)
    with pytest.raises(ValueError):
        check_routing([[2, -1, 2]], [[7, -1, 2]], 128, 3, allow_mask=True)


def unpack(panel, n, width):
    base, narrow, valid = map(int, panel[:3])
    assert valid
    bits = 2 if narrow else 4
    raw = panel[32:32 + n * width // 2].numpy().reshape(n // 256, -1)
    blocks = []
    for start in range(0, width, 16):
        count = min(16, width - start)
        codes = raw[:, start * 128:start * 128 + count * 32 * bits].reshape(-1, 256)
        values = np.stack([(codes >> i) & ((1 << bits) - 1) for i in range(0, 8, bits)], axis=1)
        data = values.reshape(n // 256, 16, count // 2, 16, 2)
        blocks.append(data.transpose(0, 1, 3, 2, 4).reshape(n, count))
    return np.concatenate(blocks, axis=1) + base


def test_physical_updates(monkeypatch):
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("E8M0 support required")
    monkeypatch.setattr(w, "_format_class", lambda t: 2)
    monkeypatch.setattr(w, "_outside_capture", lambda d: None)
    event = SimpleNamespace(record=lambda stream: None)
    monkeypatch.setattr(api, "npu_api", lambda: SimpleNamespace(Event=lambda: event, current_stream=lambda d: None))
    gen = torch.Generator().manual_seed(4)
    def pair(n, k, span):
        weight = torch.randint(256, (1, n, k // 2), dtype=torch.uint8, generator=gen)
        sf = torch.randint(105, 106 + span, (1, n, k // 32), dtype=torch.uint8, generator=gen)
        return weight, sf.view(torch.int16)

    x, y = pair(4608, 5120, 3), pair(5120, 2304, 15)
    # Exercise production preparation and update logic, replacing only NPU allocation and events.
    owner = w.PreparedWeights.__new__(w.PreparedWeights)
    owner._lock, owner._device = RLock(), x[0].device
    owner.shared, owner.fused_only, owner.use_routed_n256 = False, True, True
    owner.list_mode, owner._records = w._records([x, x], [y, y], False, "nd", None, fused_only=True, tiled=True)
    owner.count, owner._dual = 2, False
    owner._tables = {True: torch.zeros((7, 2), dtype=torch.int64)}
    owner._panels = torch.empty((2, w._PANEL_BYTES), dtype=torch.uint8)
    owner._dirty_tables, owner._pending, owner._copies_complete = False, set(), True
    owner._exported, owner._stacked, owner._staged_aliases = {}, {}, {}
    owner._retired, owner._retirement_batches = [], []
    owner._remember_storage()
    owner.commit_prepared_update()
    addresses = owner._addresses()
    assert len(set(addresses)) == 8
    panel = owner._panels[0]
    assert owner.native_n256 and owner._table is owner._tables[True]
    assert panel.numel() == 553024 and (int(panel[1]), int(panel[368673])) == (1, 0)
    for layout in (None, "n256", "fused"):
        assert owner.expert_views(1, layout=layout)["l1"][0].data_ptr() == owner.expert_views(layout=layout)[0][0][1].data_ptr()
        owner.refresh_gmm1([1], source_layout=layout)
    with pytest.raises(ValueError):
        owner.refresh_gmm1(source_layout="planar")
    for i, (original, sf) in enumerate((x, y)):
        slot, scale = owner._records[0][i]
        _, n, width = original.shape
        nd = slot.view(n // 256, -1, 256, 16).transpose(1, 2).reshape(n, width)
        order = torch.arange(n) if i else torch.arange(n).view(2, -1, 128).transpose(0, 1).reshape(-1)
        assert torch.equal(nd, original[0][order])
        assert torch.equal(scale.view(torch.uint8).reshape(n, -1), sf.view(torch.uint8)[0][order])
        np.testing.assert_array_equal(unpack(panel[368672 * i:], n, width // 16), sf.view(torch.uint8)[0][order])
    # Reverse the widths, including the half-size K256 tail of the down projection.
    for i, (_, scale) in enumerate(owner._records[1][:2]):
        scale.view(torch.uint8).random_(105, 109 if i else 121, generator=gen)
    owner.commit_prepared_update()
    for i, (_, scale) in enumerate(owner._records[1][:2]):
        raw = scale.view(torch.uint8).reshape(scale.shape[1], -1)
        np.testing.assert_array_equal(unpack(owner._panels[1, 368672 * i:], *raw.shape), raw)
    owner.expert_views(1)["l2"][1].view(torch.uint8)[0].fill_(255)
    owner.commit_prepared_update()
    assert owner._tables[True][6, 0] == 0
    owner.update_experts(indices=[0], l1=[x], l2=[y])
    assert owner._table[6, 0] == 0
    owner.update_experts(indices=[1], l1=[x], l2=[y])
    assert owner._tables[True][6, 0] == owner._panels.data_ptr()
    with pytest.raises(ValueError):
        owner.update_experts([2], [x], [y])
    original_copy = w._copy_prepared
    def fail(dst, src):
        original_copy(dst, src)
        raise RuntimeError("injected copy failure")
    monkeypatch.setattr(w, "_copy_prepared", fail)
    with pytest.raises(RuntimeError, match="injected"):
        owner.update([x, x], [y, y])
    with pytest.raises(RuntimeError, match="incomplete"):
        owner.commit_prepared_update()
    with pytest.raises(RuntimeError, match="incomplete"):
        owner.select(True)
    monkeypatch.setattr(w, "_copy_prepared", original_copy)
    owner.update([x, x], [y, y])
    assert owner.check_versions() and owner._addresses() == addresses


def test_renewal(monkeypatch):
    from deep_ep_experimental.megamoe.epoch import renew_ep32_epoch
    assert renew_ep32_epoch is api.renew_ep32_epoch
    events = []
    root, view = [api.SymmBuffer.__new__(api.SymmBuffer) for _ in range(2)]
    root._lock, root._arena, root._base, root.group = RLock(), {0: (), 1: ()}, None, object()
    root._backend_name, root._ensure_alive = "ep32", lambda: None
    root._sync_ep32 = lambda drain: events.append(("sync", drain))
    root._plan = SimpleNamespace(ep32_clear=lambda: events.append("clear"))
    root._device = 0
    from contextlib import nullcontext
    monkeypatch.setattr(api, "npu_api", lambda: SimpleNamespace(device=lambda d: nullcontext()))
    def check(group, stage, error, signature=None):
        if error:
            raise ValueError(error)
        events.append(stage)
    monkeypatch.setattr(api, "collective_check", check)
    runtime = object()
    for i, b in enumerate((root, view)):
        b._plan_options, b._runtime, b._failure, b._generation = {"domain": i}, runtime, None, 99
        b._destroyed = True
    for args in [(), (view, view)]:
        with pytest.raises(ValueError):
            api.renew_ep32_epoch(root, *args)
    assert not events
    api.renew_ep32_epoch(root, view)
    assert root._generation == view._generation == 0
    assert events == ["EP32 renewal views", ("sync", True), "EP32 renewal drain", "clear", "EP32 renewal clear"]
    def fail(drain):
        raise RuntimeError("bad CQ")
    root._sync_ep32 = fail
    with pytest.raises(ValueError, match="bad CQ"):
        api.renew_ep32_epoch(root, view)
    assert root._failure == view._failure == "bad CQ" and events.count("clear") == 1
