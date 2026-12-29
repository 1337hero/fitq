# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Regression tests for Issue #122: tp_spec-aware native TP compatibility in verify & model_card,
and accurate FITQ 2.0 universal-TP error hints (no stale --tp-safe flag references)."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from fitq.convert.model_card import summarize_manifest_for_model_card, write_model_card
from fitq.convert.settings import tp_spec_for_checkpoint
from fitq.format.container import NAMES_01, Plain8Tensor, SignVector, Writer
from fitq.format.hadamard import is_tp_col_sharded, is_tp_row_sharded
from fitq.verify import verify_target


def _plain8(
    name: str,
    rows: int,
    cols: int,
    rot_in: int,
    rot_out: int,
    sign_key: str,
    *,
    role: str = "attn",
) -> Plain8Tensor:
    return Plain8Tensor(
        name=name,
        layer=0,
        shape=(rows, cols),
        u8=torch.full((rows, cols), 129, dtype=torch.uint8),
        s_row=torch.ones(rows, dtype=torch.float32) * 0.1,
        sign_in=sign_key,
        rot_in=rot_in,
        out_neg=(torch.zeros(rows, dtype=torch.bool) if rot_out > 1 else None),
        rot_out=rot_out,
        role=role,
    )


def _write_case(
    root: Path,
    case_name: str,
    extra_records: list,
    *,
    cfg_model_type: str | None = None,
    meta_model_type: str | None = None,
) -> Path:
    out_dir = root / case_name
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = [
        SignVector("L0.in.o_proj", torch.zeros(512, dtype=torch.bool), 128),
        SignVector("L0.in.shared_256", torch.zeros(256, dtype=torch.bool), 128),
        _plain8("model.language_model.layers.0.self_attn.o_proj.weight", 256, 512, 128, 1, "L0.in.o_proj"),
        *extra_records,
    ]
    meta = {
        "snapshot": "2.0",
        "names": NAMES_01.as_dict(),
        "partial": None,
        "a8_block_size": 128,
    }
    if meta_model_type is not None:
        meta["model"] = {"model_type": meta_model_type}
    w = Writer(out_dir, root / f"sp_{case_name}", names=NAMES_01)
    for r in recs:
        w.add(r)
    w.close(meta)
    if cfg_model_type is not None:
        (out_dir / "config.json").write_text(json.dumps({"model_type": cfg_model_type}), encoding="utf-8")
    return out_dir


def test_verify_and_model_card_respect_tp_spec_replicated_indexer_wk_issue_122(tmp_path: Path):
    """GLM-5.3-Flash replicated self_attn.indexer.wk (M=128, rot_out=128) must report TP=2/TP=4 compatible,
    while a genuinely row-sharded M=128, rot_out=128 projection still reports TP=1."""
    glm_recs = [
        _plain8("model.language_model.layers.0.self_attn.indexer.wq_b.weight", 512, 256, 128, 128, "L0.in.shared_256"),
        _plain8("model.language_model.layers.0.self_attn.indexer.wk.weight", 128, 256, 128, 128, "L0.in.shared_256"),
        _plain8(
            "model.language_model.layers.0.self_attn.forget_gate.f_b_proj.weight",
            128,
            256,
            128,
            128,
            "L0.in.shared_256",
        ),
    ]

    # 1. GLM-5.3-Flash via config.json -> indexer.wk and forget_gate.f_b_proj are replicated -> TP=1, 2, 4
    glm_dir = _write_case(tmp_path, "glm53_cfg", glm_recs, cfg_model_type="glm5_next")
    tp_spec = tp_spec_for_checkpoint(glm_dir)
    assert tp_spec is not None and "self_attn.indexer.wk" in tp_spec.replicated
    assert not is_tp_row_sharded("L0.out.model.language_model.layers.0.self_attn.indexer.wk", tp_spec=tp_spec)
    assert not is_tp_col_sharded("L0.in.model.language_model.layers.0.self_attn.indexer.wk", tp_spec=tp_spec)

    v_glm = verify_target(glm_dir, require_folder_files=False)
    mc_glm = summarize_manifest_for_model_card(glm_dir)
    assert v_glm["native_tp"] == [1, 2, 4]
    assert mc_glm["native_tp"] == [1, 2, 4]
    card_path = write_model_card(glm_dir, base_model_hint="Org/GLM-5.3-Flash")
    assert card_path is not None
    card_txt = card_path.read_text(encoding="utf-8")
    assert "TP=2" in card_txt and "TP=4" in card_txt

    # 2. Same GLM-5.3-Flash checkpoint without config.json (resolves tp_spec from meta.model.model_type)
    glm_meta_dir = _write_case(tmp_path, "glm53_meta_only", glm_recs, meta_model_type="glm5_next")
    assert verify_target(glm_meta_dir, require_folder_files=False)["native_tp"] == [1, 2, 4]
    assert summarize_manifest_for_model_card(glm_meta_dir)["native_tp"] == [1, 2, 4]

    # 3. Planted control A: genuinely row-sharded self_attn.wk (M=128, rot_out=128) MUST still report TP=1
    row_wk_dir = _write_case(
        tmp_path,
        "row_sharded_wk",
        [_plain8("model.language_model.layers.0.self_attn.wk.weight", 128, 256, 128, 128, "L0.in.shared_256")],
        cfg_model_type="llama",
    )
    assert verify_target(row_wk_dir, require_folder_files=False)["native_tp"] == [1]
    assert summarize_manifest_for_model_card(row_wk_dir)["native_tp"] == [1]

    # 4. Planted control B: kimi_k3 declares .self_attn.f_b_proj as row_sharded (unlike glm5_next replicated) -> TP=1
    kimi_fb_dir = _write_case(
        tmp_path,
        "kimi_row_sharded_fb",
        [_plain8("model.language_model.layers.0.self_attn.f_b_proj.weight", 128, 256, 128, 128, "L0.in.shared_256")],
        cfg_model_type="kimi_k3",
    )
    assert verify_target(kimi_fb_dir, require_folder_files=False)["native_tp"] == [1]
    assert summarize_manifest_for_model_card(kimi_fb_dir)["native_tp"] == [1]

    # 5. Unknown/synthetic model_type safely falls back to tp_spec=None without error
    unk_dir = _write_case(
        tmp_path,
        "unknown_model_type",
        [_plain8("model.language_model.layers.0.self_attn.q_proj.weight", 512, 256, 128, 128, "L0.in.shared_256")],
        cfg_model_type="unknown_custom_arch_xyz",
    )
    assert tp_spec_for_checkpoint(unk_dir) is None
    assert verify_target(unk_dir, require_folder_files=False)["native_tp"] == [1, 2, 4]
    assert summarize_manifest_for_model_card(unk_dir)["native_tp"] == [1, 2, 4]


def test_no_stale_tp_safe_flag_in_a8_and_eval_weights_errors():
    """Error messages in a8.py and eval_weights.py must not reference removed --tp-safe CLI flag."""
    repo_root = Path(__file__).resolve().parents[1]
    for rel in ("fitq/convert/a8.py", "fitq/eval_weights.py"):
        txt = (repo_root / rel).read_text(encoding="utf-8")
        assert "--tp-safe" not in txt, f"stale --tp-safe reference found in {rel}"
