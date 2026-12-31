# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Publish fallback for filesystems without hardlink support (exFAT, some FUSE mounts).

``os.link`` raises EPERM/EOPNOTSUPP/ENOTSUP/ENOSYS there; part publishing must still land
atomically via ``os.replace`` while preserving the create-if-absent contract
(saved | same | conflict) that crash-resume relies on.
"""
from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest
import torch

from fitq.convert.runtime import stripes
from fitq.convert.runtime.atomic import publish_new
from fitq.convert.runtime.workers import save_part


def _host_supports_hardlinks(tmp_path: Path) -> bool:
    probe = tmp_path / ".hl_probe_src"
    dst = tmp_path / ".hl_probe_dst"
    probe.write_bytes(b"x")
    try:
        os.link(probe, dst)
        return True
    except OSError:
        return False
    finally:
        probe.unlink(missing_ok=True)
        dst.unlink(missing_ok=True)


@pytest.fixture(params=[errno.EPERM, errno.EOPNOTSUPP])
def no_hardlinks(request, monkeypatch):
    """Simulate filesystems without hardlink support (exFAT EPERM, FUSE EOPNOTSUPP)."""
    err = request.param

    def _boom(src, dst, *a, **k):
        raise OSError(err, os.strerror(err), str(dst))

    monkeypatch.setattr(os, "link", _boom)


def test_publish_new_prefers_hardlink(tmp_path):
    if not _host_supports_hardlinks(tmp_path):
        pytest.skip("test filesystem does not support hardlinks")
    src, dst = tmp_path / "src.bin", tmp_path / "dst.bin"
    src.write_bytes(b"payload")
    assert publish_new(src, dst) is False
    assert dst.read_bytes() == b"payload"
    assert src.stat().st_ino == dst.stat().st_ino


def test_publish_new_falls_back_to_rename(no_hardlinks, tmp_path):
    src, dst = tmp_path / "src.bin", tmp_path / "dst.bin"
    src.write_bytes(b"payload")
    assert publish_new(src, dst) is True
    assert dst.read_bytes() == b"payload"
    assert not src.exists()


def test_publish_new_reraises_unrelated_oserror(monkeypatch, tmp_path):
    def _boom(src, dst, *a, **k):
        raise OSError(errno.EIO, "Input/output error", str(dst))

    monkeypatch.setattr(os, "link", _boom)
    src, dst = tmp_path / "src.bin", tmp_path / "dst.bin"
    src.write_bytes(b"payload")
    with pytest.raises(OSError) as exc:
        publish_new(src, dst)
    assert exc.value.errno == errno.EIO
    assert not dst.exists()


def test_publish_new_fallback_refuses_overwrite(no_hardlinks, tmp_path):
    src, dst = tmp_path / "src.bin", tmp_path / "dst.bin"
    src.write_bytes(b"new")
    dst.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        publish_new(src, dst)
    assert dst.read_bytes() == b"old"


def test_save_part_without_hardlinks(no_hardlinks, tmp_path):
    obj = {"w": torch.arange(12, dtype=torch.float32).reshape(3, 4)}
    p = tmp_path / "L001.parts" / "dense.pt"
    p.parent.mkdir()
    assert save_part(p, obj) == "saved"
    assert torch.equal(torch.load(p, weights_only=False)["w"], obj["w"])
    # Resume: identical content again -> "same", first copy kept
    assert save_part(p, obj) == "same"
    # Different content -> "conflict", first copy stays, conflict record written
    other = {"w": torch.zeros(3, 4)}
    assert save_part(p, other) == "conflict"
    assert (p.parent / "dense.pt.conflict.json").is_file()
    assert torch.equal(torch.load(p, weights_only=False)["w"], obj["w"])


def test_save_shared_hall_without_hardlinks(no_hardlinks, tmp_path):
    from fitq.convert.expert_tap_fast import save_shared_hall

    p = tmp_path / "hall.pt"
    hall = torch.eye(4)
    save_shared_hall(p, hall)
    assert torch.equal(torch.load(p, weights_only=False), hall)
    save_shared_hall(p, torch.zeros(4, 4))  # create-if-absent: first copy stays
    assert torch.equal(torch.load(p, weights_only=False), hall)


def test_stripes_plan_without_hardlinks(no_hardlinks, tmp_path):
    d = tmp_path / "work" / "layers" / "L001"
    d.mkdir(parents=True)
    f1 = d / "s0000.bin"
    f1.write_bytes(b"x")
    h1 = stripes.plan(d, "L001", [8, 8], "fq4", [f1], [[0, 8]])
    assert (d / "plan.json").is_file()
    h2 = stripes.plan(d, "L001", [8, 8], "fq4", [f1], [[0, 8]])
    assert h1 == h2
    with pytest.raises(ValueError):
        stripes.plan(d, "L001", [8, 8], "fq4", [f1], [[0, 4]])
