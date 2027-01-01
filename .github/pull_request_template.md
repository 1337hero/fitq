## Summary
<!-- Briefly describe the single logical change in this PR and why it is needed. Link any related issue (`Fixes #...`). -->

## Scope & Track (check one primary track; split unrelated changes into separate PRs)
- [ ] **Track 1 — Speed, Memory & Kernel**
- [ ] **Track 2 — Quality, Algorithm & Default-Changing**
- [ ] **Track 3 — New Model Architecture Plugin**
- [ ] **Bug Fix / Docs / Tooling**

<!-- Non-test diff > ~400 lines or touching FORMAT.md? Link the pre-approved design issue here: -->

## Evidence & Verification
<!-- Fill in the section matching your track; see CONTRIBUTING.md for full details. Report only commands actually run.
     PRs missing required track receipts or exceeding ~400 non-test lines without a linked design issue are triaged/returned before deep review. -->

### Track 1 (Speed / Memory / Kernel)
- **Profiled stage / E2E impact (no cold-helper micro-opts):** <!-- >= 1% real conversion/heal/eval stage speedup or real sync/memory bottleneck eliminated -->
- **0-bit exact parity:** <!-- e.g. torch.equal / max_abs == 0.0 on N > 0 tiles vs reference, or identical fitq_manifest.json / weights_sha256 -->
- **Real target-hardware measurement (Draft if unmeasured):** <!-- GPU/CPU model, driver/toolkit, exact command, warmup, >= 2 interleaved A/B/A/B pairs (median + spread), Linux/CUDA non-regression -->
- **Memory & wall-time non-regression (memory/streaming PRs):** <!-- paired before -> after peak RSS / VRAM and wall-time delta -->
- **Sanitizer / Metal compile & multi-arch safety:** <!-- CUDA/HIP: compute-sanitizer memcheck/racecheck/synccheck = 0/0/0 + sm_80+/sm_120/sm_121/99 KiB SMEM/Wave32; Metal: real macOS compile + MPS runtime parity -->
- **I/O & crash-resume safety (if streaming/sharding touched):** <!-- interrupted-resume test preserving existing slices -->

### Track 2 (Quality / Algorithm / Defaults)
- **Controlled 1-variable A/B (`>= 2` real models, `>= ~3B`):** <!-- Same or smaller GPU weight bytes (<= +0 B) and equal calibration token count, matching PR scope (e.g. 2+ MoE models for MoE-only changes) -->
- **Zero-leak verification:** <!-- Confirmed 0 exact + passage/n-gram overlap against fitq/text/default_eval.jsonl.gz -->
- **Paired `fitq eval` + `fitq eval-compare` receipt:** <!-- Pooled & macro FwdKL (95% CI, Wilcoxon p), RevKL, Top-1, HC flips, ΔPPL, per-domain (coding/structured), + OOD check (e.g. WikiText-2) -->
- **Runtime & memory cost:** <!-- Paired conversion wall-time and peak VRAM/RAM delta -->

### Track 3 (New Model Plugin)
- **Plugin footprint:** <!-- 1-2 files under fitq/format/models/ and fitq/convert/families/, zero core edits -->
- **Real checkpoint coverage:** <!-- `fitq plan <MODEL>` = 0 unknown tensors (state header-only vs full conversion) -->
- **Contract tests:** <!-- `test_arch_plugin_contract.py` + `test_architecture_invariants.py` PASS -->
- **Checkpoint receipt (if converted):** <!-- `fitq verify` PASS + `fitq eval` summary -->

### Track 4 (Bug Fix / I/O Safety / Tooling)
- **Regression test (fail before -> pass after):** <!-- exact test reproducing the bug on main and passing here; bundle related guards per subsystem -->
- **Non-regression & legacy callers:** <!-- checked existing callers, legacy manifests/shards, optional fields; 0-bit parity + no hot-path wall-time/VRAM regression if convert/eval/heal touched -->
- **Offline / resume safety (if HF Hub or I/O touched):** <!-- `HF_HUB_OFFLINE=1` cached-repo test and/or crash-resume slice preservation test -->

## Checklist
- [ ] Single focused change (no unrelated refactors/formatting churn; `<= ~400` non-test lines or pre-discussed in an issue)
- [ ] Reviewed **Already Tested & Disproved** in `CONTRIBUTING.md`
- [ ] `pytest tests/test_architecture_invariants.py` passes (`<= 2,050` lines per core module, `<= 1,500` per family plugin)
- [ ] Non-regression: 0-bit identical outputs vs `main` (for non-math PRs) and no hot-path stage speed or peak VRAM/RAM regression
- [ ] No silent fallbacks (invalid inputs / NaN / missing SHA-256 / mismatched options fail loudly)
- [ ] `HF_HUB_OFFLINE=1` tested (if HF Hub/cache touched) and crash-resume tested (if streaming/sharding/I/O touched)
- [ ] Included unit test(s) with at least one planted-fault control
- [ ] `python3 check_spec_20.py` & `--plant-fault` verified (if format/decoder touched)
- [ ] `pytest` + `pytest tests/test_public_hygiene.py` pass cleanly (state exact commands, pass/skip counts, and hardware used; keep unmeasured GPU/Metal Track 1 PRs in `Draft`)
- [ ] FITQ 2.0 binary compatibility preserved (`fitq_manifest.json` + sharded safetensors layout)
