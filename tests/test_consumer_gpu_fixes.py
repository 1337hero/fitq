# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Regression tests for consumer-GPU / PyTorch 2.6 compatibility fixes."""
from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest
import torch

from fitq.convert.assembly import _default_write_procs
from fitq.convert.runtime import build as ext_build
from fitq.convert.runtime import clock as rt_clock

GIB = 1 << 30


def test_power_cap_w_tolerates_missing_pci_domain_id_on_pytorch_26(monkeypatch):
    """PyTorch 2.6 DeviceProperties may omit pci_domain_id; _power_cap_w must default domain to 0 instead of raising AttributeError."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(pci_bus_id=0x01, pci_device_id=0x00),
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(stdout="00000000:01:00.0, 425.00\n"),
    )
    assert rt_clock._power_cap_w("cuda:0") == pytest.approx(425.0)

    # Missing bus/device IDs cleanly return None instead of crashing.
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: SimpleNamespace())
    assert rt_clock._power_cap_w("cuda:0") is None


def test_prebuild_missing_pins_torch_cuda_arch_list_for_subprocess(monkeypatch):
    """Parallel prebuild runs with CUDA_VISIBLE_DEVICES='' and must pin TORCH_CUDA_ARCH_LIST to avoid PyTorch 2.6 IndexError."""
    seen_envs: list[dict[str, str]] = []
    monkeypatch.setattr(ext_build, "is_hip", lambda: False)
    monkeypatch.setattr(ext_build, "missing_kernels", lambda names, arch: ["fitq2_v4_fused"])

    def _fake_run(cmd, *, env, capture_output, text):
        seen_envs.append(dict(env))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    built = ext_build.prebuild_missing(["fitq2_v4_fused"], (8, 9), max_workers=2)
    assert built == ["fitq2_v4_fused"]
    assert len(seen_envs) == 1
    assert seen_envs[0]["CUDA_VISIBLE_DEVICES"] == ""
    assert seen_envs[0]["TORCH_CUDA_ARCH_LIST"] == "8.9"


def test_default_write_procs_caps_by_available_host_ram():
    """Default WritePool worker count bounds by available RAM on 16-32 GiB hosts while preserving 12x2 on high-RAM hosts."""
    assert _default_write_procs(16, 12 * GIB) == (1, 1)
    assert _default_write_procs(16, 22 * GIB) == (2, 2)
    assert _default_write_procs(16, 54 * GIB) == (6, 2)
    assert _default_write_procs(32, 128 * GIB) == (12, 2)
    assert _default_write_procs(2, 128 * GIB) == (1, 1)
