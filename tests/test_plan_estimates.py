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
