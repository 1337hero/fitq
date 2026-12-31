# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Multi-GPU dense-projection sharding helpers for ``fitq.convert.driver`` and ``driver_workers``."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Callable

import torch

from fitq.convert.capture_accel import get_affinity_cpu_count
from fitq.convert.dense_io import (
    cleanup_dense_shard_blob_dir,
    load_dense_shard_blobs,
    write_dense_shard_blobs,
)
from fitq.convert.dense_row_shard import validate_loaded_dense_part
from fitq.convert.layer import assemble_dense_tasks, plan_dense_tasks, round_dense
from fitq.convert.runner import free_cuda_mem
from fitq.convert.runtime.atomic import atomic_write_json


def load_dense_shard_inputs(dcap: Path, man: dict, task: dict, *, hsrc=None) -> tuple[dict, dict | None]:
    """Load only the H / up / H_out tensors needed by one dense shard task (supports safetensors, triu & direct H_out)."""
    return load_dense_shard_blobs(dcap, man, task, hsrc=hsrc)


def _task_row_slices(mt: dict) -> dict[str, tuple[int, int]] | None:
    rr = mt.get("row_range")
    if rr is None:
        return None
    names = mt.get("names") or ()
    if len(names) != 1:
        raise ValueError(f"dense row-shard {mt.get('tag')}: expected exactly 1 linear name, got {list(names)}")
    return {names[0]: (int(rr[0]), int(rr[1]))}


def _copy_task_meta(t: dict, *, hout_file: str | None) -> dict:
    out = {
        "tag": t["tag"], "names": list(t["names"]), "leaders": list(t["leaders"]),
        "numel": int(t["numel"]), "two": bool(t["two"]), "hout_file": hout_file,
    }
    for k in ("row_range", "full_rows", "slice_idx", "num_slices", "hout_blk"):
        if k in t:
            out[k] = t[k]
    return out


def _load_or_build_dense_plan(
    layer, l: int, pfx: str, hres: dict, hd, c, store, *, sig: str, log: Callable[[str], None],
    only: set | None = None, stage: int = 0, hsrc=None, n_gpus: int = 1,
    min_row_shard_rows: int | None = None,
) -> dict:
    """Return a resume-stable dense task plan for layer ``l`` (persists row-shard plans in ``store.dir``)."""
    plan_p = (store.dir / f"d{stage:02d}_plan.json") if store is not None else None
    if plan_p is not None and plan_p.is_file():
        try:
            saved = json.loads(plan_p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise ValueError(f"corrupt dense shard plan {plan_p}: {e}") from e
        if saved.get("sig") == sig and int(saved.get("layer", -1)) == int(l) and int(saved.get("stage", -1)) == int(stage):
            return {
                "tasks": list(saved["tasks"]),
                "order": list(saved["order"]),
                "pstats_exact": dict(saved.get("pstats_exact") or {}),
                "expected_slices": dict(saved.get("expected_slices") or {}),
            }
    hd_plan = (
        hsrc.layer_dense_shapes(l)
        if (hsrc is not None and isinstance(hd, set) and hasattr(hsrc, "layer_dense_shapes"))
        else (hd or None)
    )
    plan = plan_dense_tasks(
        layer, l, pfx, f"L{l}", hres, hd_plan, c, log, only=only, stage=stage,
        n_gpus=n_gpus, min_row_shard_rows=min_row_shard_rows,
    )
    if plan_p is not None and any(t.get("row_range") is not None for t in plan["tasks"]):
        atomic_write_json(plan_p, {
            "sig": sig, "layer": int(l), "stage": int(stage),
            "order": list(plan["order"]), "pstats_exact": plan["pstats_exact"],
            "expected_slices": dict(plan.get("expected_slices") or {}),
            "tasks": list(plan["tasks"]),
        })
    return plan


def post_dense_shards(
    layer, l: int, pfx: str, hres: dict, hd, c, store, *, capd: Path, sig: str, log: Callable[[str], None],
    only: set | None = None, stage: int = 0, hsrc=None, n_gpus: int = 1,
    min_row_shard_rows: int | None = None,
) -> tuple[dict, dict, dict, Path, list]:
    """Plan and atomically write per-leader / per-task dense shard inputs + manifest for layer ``l``.

    Packs symmetric ``H_in`` leader matrices with ``pack_sym_triu`` (~50% smaller, 0-bit exact) in parallel,
    and references non-legacy ``hsrc`` ``layer{l:03d}.pt`` directly (zero duplicate ``H_out`` disk writes).
    """
    plan = _load_or_build_dense_plan(
        layer, l, pfx, hres, hd, c, store, sig=sig, log=log, only=only, stage=stage,
        hsrc=hsrc, n_gpus=n_gpus, min_row_shard_rows=min_row_shard_rows,
    )
    tasks = plan["tasks"]
    dcap = capd / f"L{l:03d}.dshards"
    dcap.mkdir(parents=True, exist_ok=True)
    todo_tasks = [t for t in tasks if not (store.dir / f"{t['tag']}.pt").exists()]
    blob_dir, need_direct_hout, leader_files, man_tasks = write_dense_shard_blobs(
        dcap=dcap, l=l, stage=stage, hres=hres, hd=hd, hsrc=hsrc,
        tasks=tasks, todo_tasks=todo_tasks, store_dir=store.dir,
        copy_task_meta=_copy_task_meta,
        io_workers_cap=max(1, min(8, get_affinity_cpu_count())),
    )
    man = {
        "sig": sig, "layer": l, "stage": stage, "order": list(plan["order"]), "pstats_exact": plan["pstats_exact"],
        "expected_slices": dict(plan.get("expected_slices") or {}),
        "hres_meta": {"leader": dict(hres["leader"]), "n": dict(hres["n"]), "n_tok": hres.get("n_tok")},
        "leader_files": leader_files, "tasks": man_tasks,
    }
    if blob_dir != dcap:
        man["blob_dir"] = str(blob_dir)
    if need_direct_hout and any(t["two"] for t in tasks):
        hout_fname = hsrc.layer_filename(l) if (hsrc is not None and hasattr(hsrc, "layer_filename")) else f"layer{l:03d}.pt"
        man["hout_source"] = {"layer": int(l), "file": hout_fname}
    mp = dcap / f"manifest_{stage:02d}.json"
    if todo_tasks or not mp.exists():
        atomic_write_json(mp, man)
    return plan, man, leader_files, dcap, todo_tasks


def dense_stage_sharded(
    layer, l: int, pfx: str, hres: dict, hd, c, store, *, capd: Path, sig: str, log: Callable[[str], None],
    only: set | None = None, stage: int = 0, hsrc=None, n_gpus: int = 1,
    min_row_shard_rows: int | None = None,
) -> tuple[list, dict, dict]:
    """Run one independent dense stage across lead + ``--worker`` GPUs (bit-exact vs 1-GPU)."""
    can_shard = bool(store is not None and getattr(store, "claim", None) is not None)
    eff_gpus = max(2, int(n_gpus)) if (can_shard and int(n_gpus) >= 2) else (int(n_gpus) if can_shard else 1)
    plan = _load_or_build_dense_plan(
        layer, l, pfx, hres, hd, c, store if can_shard else None, sig=sig, log=log, only=only, stage=stage,
        hsrc=hsrc, n_gpus=eff_gpus, min_row_shard_rows=min_row_shard_rows,
    )
    tasks = plan["tasks"]
    if not tasks:
        return [], dict(plan["pstats_exact"]), {}

    def _resolve_hout_for(names_want: set[str], need_two: bool):
        if not need_two:
            return None
        if isinstance(hd, dict):
            return {n: hd[n] for n in names_want if n in hd}
        if hsrc is not None:
            return hsrc.layer_dense_subset(l, names_want)
        return None

    if not can_shard or len(tasks) <= 1:
        if store is not None and len(tasks) == 1:
            tag = tasks[0]["tag"]
            saved = store.load(tag)
            if saved is None:
                store.before()
                h_one = _resolve_hout_for(set(tasks[0]["names"]), bool(tasks[0]["two"]))
                r, s, o = round_dense(layer, l, pfx, f"L{l}", hres, h_one,
                                      dataclasses.replace(c, signs_done=set()), log,
                                      only=set(tasks[0]["names"]), row_slices=_task_row_slices(tasks[0]))
                saved = {"records": r, "stats": s, "orig": o}
                store.save(tag, saved)
            else:
                validate_loaded_dense_part(tasks[0], saved)
            return assemble_dense_tasks(
                plan["order"], [saved], pfx, c, plan["pstats_exact"],
                expected_slices=plan.get("expected_slices"),
            )
        h_all = hd if isinstance(hd, dict) else (
            hsrc.layer_dense_subset(l, {n for t in tasks if t["two"] for n in t["names"]}) if hsrc is not None else None
        )
        return round_dense(layer, l, pfx, f"L{l}", hres, h_all, c, log, only=only)

    plan, man, leader_files, dcap, todo_tasks = post_dense_shards(
        layer, l, pfx, hres, hd, c, store, capd=capd, sig=sig, log=log, only=only, stage=stage,
        hsrc=hsrc, n_gpus=eff_gpus, min_row_shard_rows=min_row_shard_rows,
    )
    tasks = plan["tasks"]
    t_log = (lambda msg: None if msg.startswith("  would protect ") else log(msg))

    def _run_lead_task(mt: dict) -> dict:
        hres_sub = {"leader": dict(hres["leader"]), "n": dict(hres["n"]), "H": {ld: hres["H"][ld] for ld in mt["leaders"]}}
        if "n_tok" in hres:
            hres_sub["n_tok"] = hres["n_tok"]
        if "up" in hres:
            up_sub = {ld: hres["up"][ld] for ld in mt["leaders"] if ld in hres["up"]}
            if up_sub:
                hres_sub["up"] = up_sub
        hout_sub = _resolve_hout_for(set(mt["names"]), bool(mt.get("two", True)))
        store.before()
        r, s, o = round_dense(layer, l, pfx, f"L{l}", hres_sub, hout_sub,
                              dataclasses.replace(c, signs_done=set()), t_log,
                              only=set(mt["names"]), row_slices=_task_row_slices(mt))
        saved_t = {"records": r, "stats": s, "orig": o}
        store.save(mt["tag"], saved_t)
        return saved_t

    parts_by_tag: dict[str, dict] = {}
    deferred: dict[str, dict] = {}
    completed = False
    try:
        for mt in man["tasks"]:
            tag = mt["tag"]
            saved = store.load(tag)
            if saved is not None:
                validate_loaded_dense_part(mt, saved)
                parts_by_tag[tag] = saved
            elif store.claim(tag) and store.load(tag) is None:
                parts_by_tag[tag] = _run_lead_task(mt)
            else:
                deferred[tag] = mt
        # Non-HOL polling across all deferred dense tasks with adaptive fast backoff
        poll_fn = getattr(store, "poll", None)
        while deferred:
            if poll_fn is not None:
                progressed = False
                for tag, mt in list(deferred.items()):
                    status, got_list = poll_fn(tag, [tag])
                    if status == "done":
                        del deferred[tag]
                        validate_loaded_dense_part(mt, got_list[0])
                        parts_by_tag[tag] = got_list[0]
                        progressed = True
                    elif status == "taken_over":
                        del deferred[tag]
                        parts_by_tag[tag] = _run_lead_task(mt)
                        progressed = True
                        break
                if not progressed and deferred:
                    first_tag = next(iter(deferred))
                    store.wait_tick(first_tag, [first_tag], block=True)
            else:
                tag, mt = next(iter(deferred.items()))
                del deferred[tag]
                got_list = store.wait(tag, [tag], block=True)
                if got_list is None:
                    parts_by_tag[tag] = _run_lead_task(mt)
                else:
                    validate_loaded_dense_part(mt, got_list[0])
                    parts_by_tag[tag] = got_list[0]
        completed = True
    finally:
        if completed and todo_tasks:
            (dcap / f"manifest_{stage:02d}.json").unlink(missing_ok=True)
            blob_dir = Path(man["blob_dir"]) if man.get("blob_dir") else dcap
            for lf in leader_files.values():
                (blob_dir / lf).unlink(missing_ok=True)
            seen_hf: set[str] = set()
            for mt in man["tasks"]:
                hf = mt.get("hout_file")
                if hf and hf not in seen_hf:
                    seen_hf.add(hf)
                    (blob_dir / hf).unlink(missing_ok=True)
            cleanup_dense_shard_blob_dir(man.get("blob_dir"), dcap)
    return assemble_dense_tasks(
        plan["order"], [parts_by_tag[t["tag"]] for t in tasks], pfx, c, plan["pstats_exact"],
        expected_slices=plan.get("expected_slices"),
    )


def dense_stage_sharded_multi(
    layer, l: int, pfx: str, hres: dict, hd, ctxs: list, store, *,
    capd: Path, sig: str, log: Callable[[str], None], hsrc=None, n_gpus: int = 1,
    stats_acc: dict[str, int] | None = None,
) -> list[tuple[list, dict, dict]]:
    """Run multi-output dense linears across lead + ``--worker`` GPUs grouped by input Hessian leader."""
    from fitq.convert.layer import _validate_dense_linears
    from fitq.convert.multi_round import round_dense_multi
    from fitq.format.records import SignVector

    can_shard = bool(store is not None and getattr(store, "claim", None) is not None and int(n_gpus) >= 2)
    names = _validate_dense_linears(layer, pfx, hres)
    if not can_shard or len(names) <= 1:
        return round_dense_multi(layer, l, pfx, f"L{l}", hres, hd, ctxs, log, stats_acc=stats_acc)

    # Group linears by their shared input Hessian leader so stacked siblings stay together (0-bit exact).
    by_leader: dict[str, list[str]] = {}
    for nm in names:
        ld = hres["leader"][nm]
        by_leader.setdefault(ld, []).append(nm)
    if len(by_leader) <= 1:
        return round_dense_multi(layer, l, pfx, f"L{l}", hres, hd, ctxs, log, stats_acc=stats_acc)

    mods = dict(layer.named_modules())

    def _group_cost(item: tuple[str, list[str]]) -> tuple[int, str]:
        ld, nms = item
        tot = sum(int(mods[n].weight.numel()) for n in nms if n in mods and hasattr(mods[n], "weight"))
        return (-tot, ld)

    ordered_groups = sorted(by_leader.items(), key=_group_cost)
    any_two = any(bool(c.twosided) for c in ctxs)
    tasks: list[dict] = []
    for idx, (ld, nms) in enumerate(ordered_groups):
        tot_numel = sum(int(mods[n].weight.numel()) for n in nms if n in mods and hasattr(mods[n], "weight"))
        tasks.append({
            "tag": f"d00_{idx:04d}",
            "names": list(nms),
            "leaders": [ld],
            "numel": int(tot_numel),
            "two": bool(any_two),
        })

    dcap = capd / f"L{l:03d}.dshards"
    dcap.mkdir(parents=True, exist_ok=True)
    todo_tasks = [t for t in tasks if not (store.dir / f"{t['tag']}.pt").exists()]
    blob_dir, need_direct_hout, leader_files, man_tasks = write_dense_shard_blobs(
        dcap=dcap, l=l, stage=0, hres=hres, hd=hd, hsrc=hsrc,
        tasks=tasks, todo_tasks=todo_tasks, store_dir=store.dir,
        copy_task_meta=_copy_task_meta,
        io_workers_cap=max(1, min(8, get_affinity_cpu_count())),
    )
    man = {
        "sig": sig, "layer": l, "stage": 0, "multi_output": True,
        "order": list(names),
        "hres_meta": {"leader": dict(hres["leader"]), "n": dict(hres["n"]), "n_tok": hres.get("n_tok")},
        "leader_files": leader_files, "tasks": man_tasks,
    }
    if blob_dir != dcap:
        man["blob_dir"] = str(blob_dir)
    if need_direct_hout and any_two:
        hout_fname = hsrc.layer_filename(l) if (hsrc is not None and hasattr(hsrc, "layer_filename")) else f"layer{l:03d}.pt"
        man["hout_source"] = {"layer": int(l), "file": hout_fname}
    mp = dcap / "manifest_00.json"
    if todo_tasks or not mp.exists():
        atomic_write_json(mp, man)

    def _run_lead_task(mt: dict) -> dict:
        hres_sub = {"leader": dict(hres["leader"]), "n": dict(hres["n"]), "H": {ld: hres["H"][ld] for ld in mt["leaders"]}}
        if "n_tok" in hres:
            hres_sub["n_tok"] = hres["n_tok"]
        if "up" in hres:
            up_sub = {ld: hres["up"][ld] for ld in mt["leaders"] if ld in hres["up"]}
            if up_sub:
                hres_sub["up"] = up_sub
        hout_sub = ({n: hd[n] for n in mt["names"] if n in hd} if isinstance(hd, dict) else (
            hsrc.layer_dense_subset(l, set(mt["names"])) if (hsrc is not None and any_two) else None
        ))
        store.before()
        task_ctxs = [dataclasses.replace(c, signs_done=set()) for c in ctxs]
        outs = round_dense_multi(layer, l, pfx, f"L{l}", hres_sub, hout_sub, task_ctxs, log, only=set(mt["names"]), stats_acc=stats_acc)
        saved_t = {"multi_outputs": [{"records": r_i, "stats": s_i, "orig": o_i} for r_i, s_i, o_i in outs]}
        store.save(mt["tag"], saved_t)
        return saved_t

    parts_by_tag: dict[str, dict] = {}
    deferred: dict[str, dict] = {}
    completed = False
    try:
        for mt in man["tasks"]:
            tag = mt["tag"]
            saved = store.load(tag)
            if saved is not None:
                parts_by_tag[tag] = saved
            elif store.claim(tag) and store.load(tag) is None:
                parts_by_tag[tag] = _run_lead_task(mt)
            else:
                deferred[tag] = mt
        poll_fn = getattr(store, "poll", None)
        while deferred:
            if poll_fn is not None:
                progressed = False
                for tag, mt in list(deferred.items()):
                    status, got_list = poll_fn(tag, [tag])
                    if status == "done":
                        del deferred[tag]
                        parts_by_tag[tag] = got_list[0]
                        progressed = True
                    elif status == "taken_over":
                        del deferred[tag]
                        parts_by_tag[tag] = _run_lead_task(mt)
                        progressed = True
                        break
                if not progressed and deferred:
                    first_tag = next(iter(deferred))
                    store.wait_tick(first_tag, [first_tag], block=True)
            else:
                tag, mt = next(iter(deferred.items()))
                del deferred[tag]
                got_list = store.wait(tag, [tag], block=True)
                if got_list is None:
                    parts_by_tag[tag] = _run_lead_task(mt)
                else:
                    parts_by_tag[tag] = got_list[0]
        completed = True
    finally:
        if completed and todo_tasks:
            mp.unlink(missing_ok=True)
            blob_dir_p = Path(man["blob_dir"]) if man.get("blob_dir") else dcap
            for lf in leader_files.values():
                (blob_dir_p / lf).unlink(missing_ok=True)
            seen_hf: set[str] = set()
            for mt in man["tasks"]:
                hf = mt.get("hout_file")
                if hf and hf not in seen_hf:
                    seen_hf.add(hf)
                    (blob_dir_p / hf).unlink(missing_ok=True)
            cleanup_dense_shard_blob_dir(man.get("blob_dir"), dcap)

    # Merge shard outputs in deterministic layer name order with SignVector dedup per output.
    leader_to_tag = {t["leaders"][0]: t["tag"] for t in tasks}
    seen_tags_order: list[str] = []
    for nm in names:
        tg = leader_to_tag[hres["leader"][nm]]
        if tg not in seen_tags_order:
            seen_tags_order.append(tg)
    n_out = len(ctxs)
    merged: list[tuple[list, dict, dict]] = []
    for oi in range(n_out):
        recs: list = []
        stats_i: dict = {}
        orig_i: dict = {}
        seen_signs: set[str] = set(ctxs[oi].signs_done)
        for tg in seen_tags_order:
            sub = parts_by_tag[tg]["multi_outputs"][oi]
            for r in sub["records"]:
                if isinstance(r, SignVector):
                    if r.key in seen_signs:
                        continue
                    seen_signs.add(r.key)
                recs.append(r)
            stats_i.update(sub["stats"])
            orig_i.update(sub["orig"])
        merged.append((recs, stats_i, orig_i))
    return merged


def drain_dense_shards_block(
    *, l: int, arch, ctx, dcap: Path, parts: Path, man: dict, store, clock, dev: str, log: Callable[[str], None], hsrc=None,
) -> tuple[list, dict, dict, int]:
    """Wait for or claim remaining dense shard tasks for pipelined layer ``l`` (non-HOL) and assemble."""
    tasks = man.get("tasks", [])
    tags = [t["tag"] for t in tasks]
    if not all((parts / f"{tg}.pt").exists() for tg in tags):
        pfx, blk, deferred_d = arch.layer_prefix(l), None, {}

        def _run_dtask(mt: dict) -> None:
            nonlocal blk
            hres_sub, hout_sub = load_dense_shard_inputs(dcap, man, mt, hsrc=hsrc)
            if blk is None:
                blk = arch.build_layer(l)
            with clock.phase("rounding"):
                store.before()
                r, s, o = round_dense(blk, l, pfx, f"L{l}", hres_sub, hout_sub,
                                      dataclasses.replace(ctx, signs_done=set()), log,
                                      only=set(mt["names"]), row_slices=_task_row_slices(mt))
            store.save(mt["tag"], {"records": r, "stats": s, "orig": o})

        try:
            for mt in tasks:
                tg = mt["tag"]
                if (parts / f"{tg}.pt").exists():
                    continue
                if store.claim(tg) and not (parts / f"{tg}.pt").exists():
                    _run_dtask(mt)
                else:
                    deferred_d[tg] = mt
            while deferred_d:
                progressed = False
                for tg, mt in list(deferred_d.items()):
                    st_p, _ = store.poll(tg, [tg])
                    if st_p == "done":
                        del deferred_d[tg]
                        progressed = True
                    elif st_p == "taken_over":
                        del deferred_d[tg]
                        _run_dtask(mt)
                        progressed = True
                        break
                if not progressed and deferred_d:
                    tg0 = next(iter(deferred_d))
                    store.wait_tick(tg0, [tg0], block=True)
        finally:
            if blk is not None:
                del blk
                free_cuda_mem(torch.device(dev), min_free_gib=16.0)
    loaded = []
    for mt in tasks:
        part = torch.load(parts / f"{mt['tag']}.pt", weights_only=False)
        validate_loaded_dense_part(mt, part)
        loaded.append(part)
    records, stats, orig = assemble_dense_tasks(
        man["order"], loaded, arch.layer_prefix(l), ctx, man.get("pstats_exact"),
        expected_slices=man.get("expected_slices"),
    )
    return records, stats, orig, len(tags)
