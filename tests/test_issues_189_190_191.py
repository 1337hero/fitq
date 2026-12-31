# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Regression tests for issues #189 (Ling-3 KDA memory + heal planner), #190 (asymmetric GDN reserve), and #191 (heal/drafter CLI UX)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from fitq.budget.memory import _REFERENCE_GDN_RESERVE, reference_gdn_reserve
from fitq.convert.drafter import _target_header, parser as drafter_parser
from fitq.convert.families import ling3
from fitq.convert.hout_plan import _seg_grad_window
from fitq.heal import cli as heal_cli
from fitq.heal.engine import HealConfig, plan_vram_config


# ---------------------------------------------------------------------------
# Issue #189: ling3._delta chunked checkpoint parity + heal VRAM planning
# ---------------------------------------------------------------------------


def test_ling3_delta_chunk_checkpoint_matches_unchunked_fwd_and_bwd():
    torch.manual_seed(0)
    B, T, H, dk, dv = 2, 150, 4, 16, 16
    assert T > ling3._DELTA_CKPT_CHUNK

    def _mk():
        q = torch.randn(B, T, H, dk, requires_grad=True)
        k = torch.randn(B, T, H, dk, requires_grad=True)
        v = torch.randn(B, T, H, dv, requires_grad=True)
        decay = torch.rand(B, T, H, dk).mul(0.9).add(0.05).requires_grad_(True)
        beta = torch.rand(B, T, H).mul(0.9).add(0.05).requires_grad_(True)
        return q, k, v, decay, beta

    q1, k1, v1, d1, b1 = _mk()
    q2, k2, v2, d2, b2 = (t.detach().clone().requires_grad_(True) for t in (q1, k1, v1, d1, b1))

    y_ckpt = ling3._delta(q1, k1, v1, d1, b1)
    y_ref, _ = ling3._delta_chunk(q2.new_zeros((B, H, dk, dv)), q2, k2, v2, d2, b2)
    y_ref = y_ref * (dk ** -0.5)

    assert torch.allclose(y_ckpt, y_ref, atol=1e-6, rtol=1e-6)
    g_out = torch.randn_like(y_ckpt)
    y_ckpt.backward(g_out)
    y_ref.backward(g_out)
    for t1, t2 in ((q1, q2), (k1, k2), (v1, v2), (d1, d2), (b1, b2)):
        assert t1.grad is not None and t2.grad is not None
        assert torch.allclose(t1.grad, t2.grad, atol=1e-5, rtol=1e-5)

    # Inference (no_grad) must also match exactly
    with torch.no_grad():
        y_ng = ling3._delta(q1.detach(), k1.detach(), v1.detach(), d1.detach(), b1.detach())
    assert torch.allclose(y_ng, y_ref.detach(), atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for VRAM peak check")
def test_ling3_delta_chunk_checkpoint_reduces_cuda_vram():
    dev = torch.device("cuda:0")
    torch.empty(1, device=dev)  # initialize CUDA caching allocator before resetting peak stats
    B, T, H, dk, dv = 1, 512, 8, 64, 64

    def _measure(use_ckpt: bool) -> int:
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        base_mem = int(torch.cuda.memory_allocated(dev))
        torch.cuda.reset_peak_memory_stats(dev)
        q = torch.randn(B, T, H, dk, device=dev, requires_grad=True)
        k = torch.randn(B, T, H, dk, device=dev, requires_grad=True)
        v = torch.randn(B, T, H, dv, device=dev, requires_grad=True)
        d = torch.rand(B, T, H, dk, device=dev).mul(0.9).add(0.05).requires_grad_(True)
        b = torch.rand(B, T, H, device=dev).mul(0.9).add(0.05).requires_grad_(True)
        if use_ckpt:
            y = ling3._delta(q, k, v, d, b)
        else:
            y, _ = ling3._delta_chunk(q.new_zeros((B, H, dk, dv)), q, k, v, d, b)
        y.sum().backward()
        torch.cuda.synchronize(dev)
        return max(0, int(torch.cuda.max_memory_allocated(dev)) - base_mem)

    peak_unchunked = _measure(False)
    peak_chunked = _measure(True)
    assert peak_chunked < peak_unchunked * 0.45, (
        f"expected chunked _delta peak VRAM ({peak_chunked}) << unchunked ({peak_unchunked})"
    )


def test_heal_plan_budgets_kda_recurrent_state(tmp_path):
    base_cfg = {
        "model_type": "bailing_moe_v3_vl",
        "hidden_size": 2048,
        "intermediate_size": 4096,
        "moe_intermediate_size": 512,
        "num_experts_per_tok": 8,
        "num_attention_heads": 16,
        "head_dim": 128,
        "vocab_size": 151936,
    }
    plain_dir = tmp_path / "plain"
    kda_dir = tmp_path / "kda"
    plain_dir.mkdir()
    kda_dir.mkdir()
    (plain_dir / "config.json").write_text(json.dumps(base_cfg), encoding="utf-8")
    kda_cfg = dict(base_cfg, layer_group_size=4, kda_lower_bound=-5.0)
    (kda_dir / "config.json").write_text(json.dumps(kda_cfg), encoding="utf-8")

    cfg = HealConfig()
    q_ov = (7 << 30, 24, True)
    p_plain = plan_vram_config(
        plain_dir, tmp_path / "q", device=torch.device("cpu"),
        local_batch_rows=4, seq_len=2048, cfg=cfg, q_bytes_override=q_ov,
    )
    p_kda = plan_vram_config(
        kda_dir, tmp_path / "q", device=torch.device("cpu"),
        local_batch_rows=4, seq_len=2048, cfg=cfg, q_bytes_override=q_ov,
    )
    # KDA recurrent-state estimate must increase budgeted VRAM and/or tighten checkpointing vs non-KDA
    assert (p_kda["est_vram_gib"] > p_plain["est_vram_gib"]) or (
        p_kda["n_checkpointed_layers"] > p_plain["n_checkpointed_layers"]
    )


# ---------------------------------------------------------------------------
# Issue #190: reference_gdn_reserve asymmetric heads + FITQ_SEG_GRAD_WINDOW
# ---------------------------------------------------------------------------


def test_reference_gdn_reserve_nonzero_for_asymmetric_gdn_heads(monkeypatch):
    monkeypatch.setattr("fitq.convert.runtime.gdn_fast.fast_gdn_enabled", lambda *_a, **_k: True)
    fast_mod = SimpleNamespace(torch_chunk_gated_delta_rule=SimpleNamespace(_fitq_fast_gdn=True))

    sym_arch = SimpleNamespace(
        st=None,
        M=fast_mod,
        tc={
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 16,
        },
    )
    asym_arch = SimpleNamespace(
        st=None,
        M=fast_mod,
        tc={
            "layer_types": ["linear_attention", "full_attention"],
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
        },
    )
    assert reference_gdn_reserve(sym_arch) == 0
    assert reference_gdn_reserve(asym_arch) == _REFERENCE_GDN_RESERVE


def test_seg_grad_window_env_override(monkeypatch):
    arch = SimpleNamespace(dtype=torch.bfloat16, W=1024, tc=None)
    monkeypatch.setenv("FITQ_SEG_GRAD_WINDOW", "2")
    assert _seg_grad_window(arch, 8, 2048, "cpu") == 2

    # Explicit max_window takes precedence over env var
    assert _seg_grad_window(arch, 8, 2048, "cpu", max_window=3) == 3

    # Invalid values must fail loudly (no silent fallback)
    monkeypatch.setenv("FITQ_SEG_GRAD_WINDOW", "0")
    with pytest.raises(ValueError, match="FITQ_SEG_GRAD_WINDOW"):
        _seg_grad_window(arch, 8, 2048, "cpu")

    monkeypatch.setenv("FITQ_SEG_GRAD_WINDOW", "bogus")
    with pytest.raises(ValueError, match="FITQ_SEG_GRAD_WINDOW"):
        _seg_grad_window(arch, 8, 2048, "cpu")


# ---------------------------------------------------------------------------
# Issue #191: fitq heal HF repo ID resolution + fitq drafter TARGET message
# ---------------------------------------------------------------------------


def test_heal_cli_resolves_orig_hf_repo_id_offline(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    fake_orig = tmp_path / "cached_model"
    fake_orig.mkdir()
    (fake_orig / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
    fake_quant = tmp_path / "quant_model"
    fake_quant.mkdir()

    seen: dict[str, object] = {}

    def _fake_resolve(spec, *, headers_only=False):
        seen["spec"] = str(spec)
        return fake_orig

    def _fake_heal(orig_dir, quant_dir, **_kwargs):
        seen["orig_dir"] = orig_dir
        return SimpleNamespace(
            b0_val_kl=0.1,
            best_val_kl=0.09,
            best_val_kl_delta_pct=-10.0,
            best_step=1,
            best_alpha=1.0,
            n_gpus=1,
            sec_per_step=1.0,
            train_elapsed_s=1.0,
            total_elapsed_s=1.0,
            peak_vram_gib=1.0,
            as_dict=lambda: {},
        )

    monkeypatch.setattr("fitq.plan.resolve_model_dir", _fake_resolve)
    monkeypatch.setattr("fitq.heal.engine.heal_checkpoint", _fake_heal)

    rc = heal_cli.main(["org/demo-model", str(fake_quant), "--in-place"])
    assert rc == 0
    assert seen["spec"] == "org/demo-model"
    assert seen["orig_dir"] == fake_orig


def test_heal_cli_missing_config_fails_loudly(tmp_path, capsys):
    empty_dir = tmp_path / "not_a_model"
    empty_dir.mkdir()
    quant_dir = tmp_path / "quant"
    quant_dir.mkdir()
    rc = heal_cli.main([str(empty_dir), str(quant_dir), "--in-place"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "missing config.json" in err


def test_drafter_target_header_error_mentions_target_and_local_folder(tmp_path):
    with pytest.raises(SystemExit) as exc:
        _target_header(str(tmp_path / "org/some-hf-repo"))
    msg = str(exc.value)
    assert msg.startswith("TARGET ")
    assert "--target" not in msg
    assert "Hugging Face repo ID" in msg

    help_text = drafter_parser().format_help()
    assert "Local quantized FITQ 2.0 model folder" in help_text


def test_ling3_delta_invokes_checkpoint_on_cpu_when_long(monkeypatch):
    calls: list[int] = []
    real_ckpt = torch.utils.checkpoint.checkpoint

    def _spy(fn, *args, **kwargs):
        calls.append(1)
        assert kwargs.get("use_reentrant") is False
        assert kwargs.get("preserve_rng_state") is False
        return real_ckpt(fn, *args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", _spy)
    B, T, H, dk, dv = 1, 130, 2, 8, 8
    q = torch.randn(B, T, H, dk, requires_grad=True)
    k = torch.randn(B, T, H, dk, requires_grad=True)
    v = torch.randn(B, T, H, dv, requires_grad=True)
    d = torch.rand(B, T, H, dk).mul(0.9).add(0.05).requires_grad_(True)
    b = torch.rand(B, T, H).mul(0.9).add(0.05).requires_grad_(True)
    ling3._delta(q, k, v, d, b)
    assert len(calls) == 3  # ceil(130 / 64) == 3 chunks


def test_heal_cli_dry_run_does_not_resolve_hf_repo_and_bad_quant_fails_before_resolve(monkeypatch, tmp_path, capsys):
    called = []

    def _boom(*_a, **_k):
        called.append(1)
        raise AssertionError("resolve_model_dir should not be called")

    monkeypatch.setattr("fitq.plan.resolve_model_dir", _boom)
    rc_dry = heal_cli.main(["org/uncached-model", str(tmp_path / "q"), "--dry-run"])
    assert rc_dry == 0
    assert called == []

    rc_bad_q = heal_cli.main(["org/uncached-model", str(tmp_path / "missing_q"), "--in-place"])
    assert rc_bad_q == 2
    assert called == []
    assert "does not exist" in capsys.readouterr().err

