# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Regression tests for fitq plan VRAM, scratch disk, and dense conversion ETA accuracy."""
from __future__ import annotations

import pytest

from fitq import cli_ux
from fitq import plan as fq_plan
from fitq.budget import memory as mem

GIB = 1 << 30


def test_qwen3_8b_consumer_24gb_fast_conversion_plan_estimates():
    """Dense 8B on a 24 GiB 1/64-FP64 GPU (--fast-conversion) reflects auto-segment VRAM, 128-row segmented scratch, and dense ETA."""
    # Qwen3-8B geometry: 36L, hidden=4096, ffn=12288, ~201M params/layer, 8.19B total
    est = mem.estimate_conversion_resources(
        n_layers=36,
        hidden_size=4096,
        max_layer_params=201_000_000,
        max_linear_dim=12288,
        is_moe=False,
        calib_rows=128,
        total_params=8_190_000_000,
        orig_model_bytes=16_400_000_000,
        n_gpus=1,
        fused_hout=False,
        gpu_free_vram_bytes=23 * GIB,
    )
    # Auto segment packs multiple layers on a 24 GiB GPU, cutting scratch disk from ~235 GB to ~45-60 GB
    # while raising expected peak VRAM from ~7.7 GiB to ~15-20 GiB (min VRAM stays ~8-10 GiB).
    assert est["estimated_hout_segment"] >= 6
    assert 40.0 <= est["estimated_scratch_disk_gb"] <= 65.0
    assert 15.0 <= est["estimated_gpu_vram_gib"] <= 20.5
    assert 7.5 <= est["min_gpu_vram_gib"] <= 10.5
    assert est["recommended_segment"] == "auto"

    # Without probed GPU VRAM, conservative segment=1 fallback stays intact.
    est_nogpu = mem.estimate_conversion_resources(
        n_layers=36,
        hidden_size=4096,
        max_layer_params=201_000_000,
        max_linear_dim=12288,
        is_moe=False,
        calib_rows=128,
        total_params=8_190_000_000,
        orig_model_bytes=16_400_000_000,
        n_gpus=1,
        fused_hout=False,
    )
    assert est_nogpu["estimated_hout_segment"] == 1
    assert est_nogpu["estimated_scratch_disk_gb"] > est["estimated_scratch_disk_gb"] * 2.0


def test_dense_convert_eta_calibrated_for_consumer_ada_and_datacenter():
    """Dense ETA matches measured ~40 min on 1x 1/64-FP64 GPU (8B fast) and ~87 min on 1x 1/2-FP64 GPU (27B default)."""
    consumer_probe = {"backend": "cuda", "fp64_tier": "1/64"}
    dc_probe = {"backend": "cuda", "fp64_tier": "1/2"}

    eta_8b_fast = cli_ux.estimate_convert_eta_seconds(
        kept_gpu_params=8_190_000_000,
        is_moe=False,
        fast_conversion=True,
        n_gpus=1,
        probe_info=consumer_probe,
    )
    eta_8b_def = cli_ux.estimate_convert_eta_seconds(
        kept_gpu_params=8_190_000_000,
        is_moe=False,
        fast_conversion=False,
        n_gpus=1,
        probe_info=consumer_probe,
    )
    assert 2100.0 <= eta_8b_fast["seconds"] <= 2700.0, f"8B fast consumer ETA out of band: {eta_8b_fast}"
    assert eta_8b_fast["seconds"] < eta_8b_def["seconds"]

    eta_27b_dc_def = cli_ux.estimate_convert_eta_seconds(
        kept_gpu_params=27_000_000_000,
        is_moe=False,
        fast_conversion=False,
        n_gpus=1,
        probe_info=dc_probe,
    )
    eta_27b_dc_fast = cli_ux.estimate_convert_eta_seconds(
        kept_gpu_params=27_000_000_000,
        is_moe=False,
        fast_conversion=True,
        n_gpus=1,
        probe_info=dc_probe,
    )
    assert 4800.0 <= eta_27b_dc_def["seconds"] <= 6000.0, f"27B default DC ETA out of band: {eta_27b_dc_def}"
    assert 3000.0 <= eta_27b_dc_fast["seconds"] <= 4000.0, f"27B fast DC ETA out of band: {eta_27b_dc_fast}"


def test_format_plan_table_displays_auto_segment_and_min_vram():
    """format_plan_table shows both expected peak VRAM under auto segment and min VRAM for --segment 1."""
    est = mem.estimate_conversion_resources(
        n_layers=36,
        hidden_size=4096,
        max_layer_params=201_000_000,
        max_linear_dim=12288,
        is_moe=False,
        calib_rows=128,
        total_params=8_190_000_000,
        orig_model_bytes=16_400_000_000,
        n_gpus=1,
        fused_hout=False,
        gpu_free_vram_bytes=23 * GIB,
    )
    plan_doc = {
        "uniform_bits": None,
        "fast_conversion": True,
        "summary": {
            "is_moe": False,
            "n_layers": 36,
            "total_params": 8_190_000_000,
            "has_vision": False,
            "has_mtp": False,
            "disk_gb": 4.14,
            "gpu_weights_gb": 4.14,
            "host_table_gb": 0.0,
            "predicted_bpw": 3.5,
            "final_bpw": 3.5,
            "code_shares": {"fq3p5": 1.0},
            "alloc": "fast",
            "allocation_source": "heuristic_no_sensitivity",
            "native_tp": [1, 2, 4, 8],
            "rot_in_sharded_max": 128,
            "active_read_gb_1u": 4.14,
            "active_read_gb_8u": 4.14,
            "conversion_resources": est,
        },
    }
    tbl = fq_plan.format_plan_table(plan_doc)
    assert f"segment={est['estimated_hout_segment']}" in tbl
    assert f"min ~{est['min_gpu_vram_gib']:.1f} GiB with --segment 1" in tbl


def test_multi_gpu_moe_fused_plan_scales_host_ram_and_vram():
    """Multi-GPU fused MoE Fisher+H_out scales Host RAM with n_gpus and accounts for Fisher VRAM overhead."""
    est_1g = mem.estimate_conversion_resources(
        n_layers=40,
        hidden_size=2048,
        max_layer_params=1_400_000_000,
        max_linear_dim=2048,
        is_moe=True,
        total_params=56_820_000_000,
        orig_model_bytes=113_640_000_000,
        n_gpus=1,
        fused_hout=True,
    )
    est_4g = mem.estimate_conversion_resources(
        n_layers=40,
        hidden_size=2048,
        max_layer_params=1_400_000_000,
        max_linear_dim=2048,
        is_moe=True,
        total_params=56_820_000_000,
        orig_model_bytes=113_640_000_000,
        n_gpus=4,
        fused_hout=True,
    )
    assert est_4g["estimated_host_ram_gib"] >= 100.0
    assert est_4g["estimated_host_ram_gib"] > est_1g["estimated_host_ram_gib"] * 3.0
    assert 14.0 <= est_4g["estimated_gpu_vram_gib"] <= 22.0


def test_also_out_uniform_spec_pins_plain8_roles(tmp_path, monkeypatch):
    """resolve_multi_output_plan pins PLAIN8_PINNED_ROLES (mixer/ple_proj/indexer) to plain8 on uniform --also-out specs."""
    import argparse
    from types import SimpleNamespace
    from fitq.convert import multi_output as mo
    from fitq.format.codes import CodeChoice

    sp = mo.AlsoOutSpec(
        index=0,
        raw=f"{tmp_path / 'out_fq4'}=fq4",
        folder=tmp_path / "out_fq4",
        kind="uniform",
        uniform_spec="fq4",
    )
    a = argparse.Namespace(
        out=str(tmp_path / "out_main"), also_out=[], role_code=None, effort=None, kernel="auto",
        allow_split_groups=False, width_map=None, bits=4, code="fq4", starts=1,
        table_choice="exact", embedding_choice="int8row", protect="off",
        rounding="twosided", moe_experts="twosided", moe_dense="twosided",
        upstream="auto", seed=0, format="2.0", head="plain8", mtp="omit",
        vision="omit", mtp_experts=None, moe_keep=None,
    )
    fake_arch = SimpleNamespace(ck=object(), st=None, n_layers=1, D=2048, moe=True)
    monkeypatch.setattr(mo.wm, "units", lambda _ck: {"model.layers.0.attn_hyper_connection.input_mix_weight_down": "mixer"})
    monkeypatch.setattr(mo, "protect_plan", lambda *args, **kwargs: None)
    monkeypatch.setattr(mo, "recipe_of", lambda *args, **kwargs: {"format": "2.0"})

    prim_choice = CodeChoice("fq4", "1x", snapshot="2.0", starts=1)
    plan = mo.resolve_multi_output_plan(
        [sp],
        a=a,
        arch=fake_arch,
        st=None,
        work=tmp_path / "work",
        primary_choice=prim_choice,
        primary_role_choice={},
        primary_sig_inputs={"format": "2.0"},
        mtp_choice="omit",
        head_choice="plain8",
        up_on=False,
        log=lambda _msg: None,
    )
    assert plan is not None and len(plan.outputs) == 1
    rc = plan.outputs[0].role_choice
    assert rc["mixer"] == "plain8"
    assert rc["ple_proj"] == "plain8"
    assert rc["indexer"] == "plain8"


def test_init_or_resume_state_relativizes_sizing_and_reports_out_change(tmp_path):
    """Moving --work must not trigger a bogus [changed: sizing] hint, and changing --out must report [changed: out]."""
    from fitq import quantize as q

    work1 = tmp_path / "w1"
    work1.mkdir()
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    base_plan = {
        "model": str(tmp_path / "model"),
        "work": str(work1),
        "out": str(out1),
        "gpus": [0],
        "sizing": {"mode": "auto_bpw", "target_bpw": 2.75, "auto_width_map": str(work1 / "auto_width_map.json")},
        "stages": [{"name": "convert", "module": "fitq.convert.driver", "argv": ["--work", str(work1)]}],
    }
    q._init_or_resume_state(base_plan)

    work2 = tmp_path / "w2"
    work2.mkdir()
    (work2 / "pipeline_state.json").write_text((work1 / "pipeline_state.json").read_text())
    moved_plan = {
        **base_plan,
        "work": str(work2),
        "out": str(out2),
        "sizing": {"mode": "auto_bpw", "target_bpw": 2.75, "auto_width_map": str(work2 / "auto_width_map.json")},
        "stages": [{"name": "convert", "module": "fitq.convert.driver", "argv": ["--work", str(work2)]}],
    }
    with pytest.raises(q.QuantizeError) as exc:
        q._init_or_resume_state(moved_plan)
    msg = str(exc.value)
    assert "[changed: out]" in msg, f"expected [changed: out], got: {msg}"
    assert "sizing" not in msg, f"relativized auto_width_map must not falsely blame sizing: {msg}"
