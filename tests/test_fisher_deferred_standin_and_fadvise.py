# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Unit tests for deferred unshared 3D expert stand-ins and carry/spill page-cache eviction."""
from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.nn as nn

from fitq.budget.fisher_hout import FisherHoutAccumulator
from fitq.budget.fisher_sens import _build_layer_standin_deltas, _map_linear_modules_to_units
from fitq.budget.inspect_model import AllocUnit
from fitq.budget.sens_chunk import DiskActSpill
from fitq.budget.sens_fast import populate_deferred_expert_standins


class _TinyMoELayer(nn.Module):
    def __init__(self, e: int = 4, d: int = 32, inter: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        self.experts = nn.Module()
        self.experts.gate_up_proj = nn.Parameter(torch.randn(e, 2 * inter, d))
        self.experts.down_proj = nn.Parameter(torch.randn(e, d, inter))


def test_deferred_unshared_expert_standins_bit_exact_and_planted_fault() -> None:
    torch.manual_seed(42)
    layer = _TinyMoELayer()
    units = [
        AllocUnit(
            uid="L0.proj", layer=0, role="attn", keys=("model.layers.0.proj.weight",),
            numel=32 * 32, out_rows=32, importance=1.0, is_expert=False,
        ),
        AllocUnit(
            uid="L0.experts.gate_up", layer=0, role="mlp",
            keys=("model.layers.0.experts.gate_up_proj",), numel=4 * 32 * 32,
            out_rows=4 * 32, importance=1.0, is_expert=True, expert_kind="gate_up",
        ),
        AllocUnit(
            uid="L0.experts.down", layer=0, role="mlp",
            keys=("model.layers.0.experts.down_proj",), numel=4 * 32 * 16,
            out_rows=4 * 32, importance=1.0, is_expert=True, expert_kind="down",
        ),
    ]
    dev = torch.device("cpu")
    specs = ["fq3_eq"]

    eager_w, eager_p, eager_u = _build_layer_standin_deltas(
        layer, 0, "model.layers.0.", units, None, specs,
        dev=dev, base_seed=7, rot_in_max=16, defer_unshared_experts=False,
    )
    defer_w, defer_p, defer_u = _build_layer_standin_deltas(
        layer, 0, "model.layers.0.", units, None, specs,
        dev=dev, base_seed=7, rot_in_max=16, defer_unshared_experts=True,
    )
    _, ex_units = _map_linear_modules_to_units(layer, defer_p, defer_u)
    gu_pid = ex_units["L0.experts.gate_up"][1]
    dn_pid = ex_units["L0.experts.down"][1]

    # Before deferred build: dense stand-in is populated, 3D expert stand-ins are NOT allocated yet.
    assert defer_w[id(layer.proj.weight)]["fq3_eq"].shape == layer.proj.weight.shape
    assert defer_w[gu_pid] == {}
    assert defer_w[dn_pid] == {}

    populate_deferred_expert_standins(
        defer_w, ex_units, defer_p, ("L0.experts.gate_up", "L0.experts.down"), specs,
        seed=7, rot_in_max=16, dev=dev,
    )
    for pid in (id(layer.proj.weight), gu_pid, dn_pid):
        assert torch.equal(defer_w[pid]["fq3_eq"], eager_w[pid]["fq3_eq"])

    # Planted-fault control: mutating one expert weight must diverge from eager stand-in.
    with torch.no_grad():
        layer.experts.down_proj[0, 0, 0] += 5.0
    fault_w, fault_p, fault_u = _build_layer_standin_deltas(
        layer, 0, "model.layers.0.", units, None, specs,
        dev=dev, base_seed=7, rot_in_max=16, defer_unshared_experts=True,
    )
    _, fault_ex = _map_linear_modules_to_units(layer, fault_p, fault_u)
    populate_deferred_expert_standins(
        fault_w, fault_ex, fault_p, ("L0.experts.gate_up", "L0.experts.down"), specs,
        seed=7, rot_in_max=16, dev=dev,
    )
    assert not torch.equal(fault_w[dn_pid]["fq3_eq"], eager_w[dn_pid]["fq3_eq"])


@pytest.mark.skipif(
    not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")),
    reason="posix_fadvise unavailable on this platform",
)
def test_disk_act_spill_and_hout_carry_evict_page_cache(tmp_path: Path) -> None:
    spill = DiskActSpill(tmp_path / "spill")
    t = torch.randn((4, 8), dtype=torch.bfloat16)
    fadvise_calls: list[tuple[int, int, int, int]] = []
    real_fadvise = os.posix_fadvise

    def _spy_fadvise(fd: int, offset: int, length: int, advice: int) -> None:
        fadvise_calls.append((fd, offset, length, advice))
        real_fadvise(fd, offset, length, advice)

    with mock.patch("os.posix_fadvise", side_effect=_spy_fadvise):
        spill.put(0, t)
    assert any(advice == os.POSIX_FADV_DONTNEED for _, _, _, advice in fadvise_calls)
    out = spill.pop(0, torch.device("cpu"), torch.bfloat16)
    assert torch.equal(out, t)

    # Verify FisherHoutAccumulator._persist_layer calls _fadvise_dontneed_path on carry write and read when not RAM-cached.
    class _StubArch:
        n_layers = 1
        def identity(self):
            return {"model": "stub"}

    ids = torch.zeros((4, 8), dtype=torch.long)
    acc = FisherHoutAccumulator(
        tmp_path / "hout", arch=_StubArch(), ids_all=ids, text_dir=tmp_path,
        n_probes=1, seed=0, sh_idx=0, sh_num=1, my_pos=[0, 1, 2, 3],
        persist_carry=True, huge_layer_vram=True,
    )
    acc._mem_carry_budget = 0
    rec0 = {"dense": {"w": torch.ones(6, dtype=torch.float32)}, "dense_triu": {"w": 3}}
    rec1 = {"dense": {"w": torch.ones(6, dtype=torch.float32)}, "dense_triu": {"w": 3}}

    evicted: list[Path] = []
    with mock.patch("fitq.budget.fisher_hout._fadvise_dontneed_path", side_effect=lambda p: evicted.append(Path(p))):
        acc.begin_chunk(0, 2, 4, [(0, 0)])
        acc._persist_layer(0, rec0, rem=0, c1=2, is_last=False)
        acc.commit_chunk_after_ckpt()
        acc.begin_chunk(2, 4, 4, [(0, 0)])
        acc._persist_layer(0, rec1, rem=0, c1=4, is_last=False)
    names = [p.name for p in evicted]
    assert "r2_layer000.pt" in names
    assert names.count("r2_layer000.pt") == 2  # once on write, once on read
    assert "r4_layer000.pt" in names


def test_deferred_expert_standin_cpu_out_dev_and_need_b_excludes_deferred() -> None:
    """Deferred stand-ins respect out_dev=cpu (CPU-orig + GPU-staged experts) and exclude deferred experts from need_b."""
    torch.manual_seed(19)
    layer = _TinyMoELayer()
    units = [
        AllocUnit(
            uid="L0.proj", layer=0, role="attn", keys=("model.layers.0.proj.weight",),
            numel=32 * 32, out_rows=32, importance=1.0, is_expert=False,
        ),
        AllocUnit(
            uid="L0.experts.gate_up", layer=0, role="mlp",
            keys=("model.layers.0.experts.gate_up_proj",), numel=4 * 32 * 32,
            out_rows=4 * 32, importance=1.0, is_expert=True, expert_kind="gate_up",
        ),
        AllocUnit(
            uid="L0.experts.down", layer=0, role="mlp",
            keys=("model.layers.0.experts.down_proj",), numel=4 * 32 * 16,
            out_rows=4 * 32, importance=1.0, is_expert=True, expert_kind="down",
        ),
    ]
    dev = torch.device("cpu")
    specs = ["fq3_eq"]

    # 1. need_b excludes deferred 3D experts so dense standin_cache_cpu stays enabled under tight max_cache_bytes.
    # Dense proj is 32*32*4 = 4,096 B; 3D experts add 24,576 B (total 28,672 B). Budget 8,192 B fits dense only.
    cache_defer: dict = {}
    defer_w, defer_p, defer_u = _build_layer_standin_deltas(
        layer, 0, "model.layers.0.", units, None, specs,
        dev=dev, base_seed=7, rot_in_max=16,
        standin_cache_cpu=cache_defer, remaining_visits_after=1, max_cache_bytes=8192,
        defer_unshared_experts=True,
    )
    assert 0 in cache_defer, "dense standin_cache_cpu should NOT be disabled by deferred 3D experts"
    assert set(cache_defer[0].keys()) == {("L0.proj", 0, "fq3_eq")}

    # Control: without deferral, total need_b (28,672 B) exceeds 8,192 B so layer 0 is not cached.
    cache_eager: dict = {}
    _build_layer_standin_deltas(
        layer, 0, "model.layers.0.", units, None, specs,
        dev=dev, base_seed=7, rot_in_max=16,
        standin_cache_cpu=cache_eager, remaining_visits_after=1, max_cache_bytes=8192,
        defer_unshared_experts=False,
    )
    assert 0 not in cache_eager

    # 2. populate_deferred_expert_standins passes out_dev=cpu (CPU-orig + GPU-staged clean experts) and keeps outputs on CPU.
    _, ex_units = _map_linear_modules_to_units(layer, defer_p, defer_u)
    seen_out_devs: list[torch.device | None] = []
    import fitq.budget.probe_math as pm

    orig_ex_weights = pm._expert_weights

    def _spy_ex_weights(W, pair_specs, **kw):
        seen_out_devs.append(kw.get("out_dev"))
        return orig_ex_weights(W, pair_specs, **kw)

    with mock.patch("fitq.budget.probe_math._expert_weights", side_effect=_spy_ex_weights):
        populate_deferred_expert_standins(
            defer_w, ex_units, defer_p, ("L0.experts.gate_up", "L0.experts.down"), specs,
            seed=7, rot_in_max=16, dev=dev, out_dev=torch.device("cpu"),
        )
    assert seen_out_devs == [torch.device("cpu"), torch.device("cpu")]
    for uid in ("L0.experts.gate_up", "L0.experts.down"):
        pid = ex_units[uid][1]
        assert defer_w[pid]["fq3_eq"].device.type == "cpu"
