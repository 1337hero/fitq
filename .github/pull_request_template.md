## Summary
<!-- Briefly describe the single logical change in this PR and why it is needed. Link any related issue (`Fixes #...`). -->

## Scope & Track (check one primary track; split unrelated changes into separate PRs)
- [ ] **Track 1 — Speed, Memory & Kernel**
- [ ] **Track 2 — Quality, Algorithm & Default-Changing**
- [ ] **Track 3 — New Model Architecture Plugin**
- [ ] **Bug Fix / Docs / Tooling**

<!-- Non-test diff > ~400 lines or touching FORMAT.md? Link the pre-approved design issue here: -->

## Evidence & Verification
<!-- Fill in the section matching your track; see CONTRIBUTING.md for full details. Report only commands actually run. -->

### Track 1 (Speed / Memory / Kernel)
- **0-bit exact parity:** <!-- e.g. torch.equal / max_abs == 0.0 on N > 0 tiles vs reference, or identical fitq_manifest.json / weights_sha256 -->
- **Real target-hardware measurement (Draft if unmeasured):** <!-- GPU/CPU model, toolkit, exact command, warmup/reps, paired interleaved A/B ratio (not <1% noise), microbench vs end-to-end -->
- **Memory & wall-time non-regression (memory/streaming PRs):** <!-- paired before -> after peak RSS / VRAM and wall-time delta -->
- **Sanitizer / Metal compile & multi-arch safety:** <!-- CUDA/HIP: compute-sanitizer memcheck/racecheck/synccheck = 0/0/0 + sm_80+/sm_120/sm_121/99 KiB SMEM/Wave32; Metal: real macOS compile + MPS runtime parity -->
- **I/O & crash-resume safety (if streaming/sharding touched):** <!-- interrupted-resume test preserving existing slices -->

### Track 2 (Quality / Algorithm / Defaults)
- **Controlled 1-variable A/B:** <!-- Same or smaller GPU weight bytes (<= +0 B) and equal calibration token count -->
- **Zero-leak verification:** <!-- Confirmed 0 exact + passage/n-gram overlap against fitq/text/default_eval.jsonl.gz -->
- **Paired `fitq eval` + `fitq eval-compare` receipt:** <!-- FwdKL (pooled & macro, 95% CI, Wilcoxon p), RevKL, Top-1, HC flips, ΔPPL, + OOD check (e.g. WikiText-2) -->
- **Cross-architecture check (for default changes):** <!-- Dense + MoE results -->

### Track 3 (New Model Plugin)
- **Plugin footprint:** <!-- 1-2 files under fitq/format/models/ and fitq/convert/families/, zero core edits -->
- **Real checkpoint coverage:** <!-- `fitq plan <MODEL>` = 0 unknown tensors (state header-only vs full conversion) -->
- **Contract tests:** <!-- `test_arch_plugin_contract.py` + `test_architecture_invariants.py` PASS -->
- **Checkpoint receipt (if converted):** <!-- `fitq verify` PASS + `fitq eval` summary -->

### Track 4 (Bug Fix / I/O Safety / Tooling)
- **Regression test (fail before -> pass after):** <!-- exact test reproducing the bug on main and passing here -->
- **Blast-radius & legacy callers:** <!-- checked existing callers, legacy manifests/shards, optional fields -->
- **Offline / resume safety (if HF Hub or I/O touched):** <!-- `HF_HUB_OFFLINE=1` cached-repo test and/or crash-resume slice preservation test -->

## Checklist
- [ ] Single focused change (no unrelated refactors/formatting churn; `<= ~400` non-test lines or pre-discussed in an issue)
- [ ] Reviewed **Already Tested & Disproved** in `CONTRIBUTING.md`
- [ ] `pytest tests/test_architecture_invariants.py` passes (`<= 2,050` lines per core module, `<= 1,500` per family plugin)
- [ ] No silent fallbacks (invalid inputs / NaN / missing SHA-256 / mismatched options fail loudly)
- [ ] `HF_HUB_OFFLINE=1` tested (if HF Hub/cache touched) and crash-resume tested (if streaming/sharding/I/O touched)
- [ ] Included unit test(s) with at least one planted-fault control
- [ ] `python3 check_spec_20.py` & `--plant-fault` verified (if format/decoder touched)
- [ ] `pytest` + `pytest tests/test_public_hygiene.py` pass cleanly (state exact commands, pass/skip counts, and hardware used; keep unmeasured GPU/Metal Track 1 PRs in `Draft`)
- [ ] FITQ 2.0 binary compatibility preserved (`fitq_manifest.json` + sharded safetensors layout)
