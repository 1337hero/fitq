# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake
"""Regression tests for Issue #220: run_mtp_stream reads file-backed Streams via stream_reader."""
from __future__ import annotations

import contextlib
from pathlib import Path

import pytest
import torch

from fitq.convert import ends
from fitq.convert.runtime import streamio
from fitq.convert.runtime.workers import Stream


class _DummyHooks:
    def __init__(self) -> None:
        self.valid_mask = None
        self.masks: list[torch.Tensor | None] = []
        self.resets = 0

    def reset_call(self) -> None:
        self.resets += 1
        self.masks.append(None if self.valid_mask is None else self.valid_mask.clone())


class _DummyRecd:
    def __init__(self) -> None:
        self.valid_mask = None


class _DummyArch:
    def __init__(self) -> None:
        self.schedule = [0, 1]
        self.seen_h: list[torch.Tensor] = []
        self.seen_ids: list[torch.Tensor] = []
        self.sidecar_calls: list[tuple[object, int, torch.Tensor | None]] = []

    def mtp_input(self, h: torch.Tensor) -> torch.Tensor:
        return h

    def run_mtp(self, mtp_mod, h_mtp: torch.Tensor, ids: torch.Tensor) -> None:
        self.seen_h.append(h_mtp.detach().cpu().clone())
        self.seen_ids.append(ids.detach().cpu().clone())

    @contextlib.contextmanager
    def bind_sidecar(self, sc_in, sc_out, seq_full, valid_mask=None):
        self.sidecar_calls.append((sc_in, seq_full, None if valid_mask is None else valid_mask.clone()))
        yield


class _DummySidecarStore:
    def __init__(self, stream_name: str) -> None:
        self.plans = {stream_name: object()}
        self.opened: list[tuple[str, int, int, object, bool]] = []
        self._step = 0

    @contextlib.contextmanager
    def open_step(self, stream_name: str, step: int, row_bs: int, dev, *, skip_writers: bool = False):
        self.opened.append((stream_name, step, row_bs, dev, skip_writers))
        store = self

        class _StepIO:
            def next_inputs(self, seq_full: int) -> str:
                tag = f"sc-{store._step}-{seq_full}"
                store._step += 1
                return tag

        yield _StepIO()


class _PoisonedTensor:
    """Raises if code slices stream.h[parity] directly instead of reading via stream_reader."""

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype) -> None:
        self.shape = torch.Size(shape)
        self.dtype = dtype

    def __getitem__(self, item):
        raise AssertionError("run_mtp_stream must use stream_reader for file-backed streams, not stream.h[parity][rows]")


def test_run_mtp_stream_uses_stream_reader_for_file_backed_stream(tmp_path: Path, monkeypatch):
    """File-backed streams read via stream_reader (os.pread) rather than slicing MAP_SHARED stream.h."""
    N, S, D = 5, 8, 16
    ids = torch.arange(N * S, dtype=torch.long).view(N, S)
    vm = torch.ones((N, S), dtype=torch.bool)
    vm[0, 5:] = False
    vm[3, 4:] = False

    st = Stream(tmp_path, "base", ids, D, torch.bfloat16, valid_mask=vm)
    expected = torch.randn((N, S, D), dtype=torch.bfloat16)
    st.h[0].copy_(expected)
    st.h[0] = _PoisonedTensor((N, S, D), torch.bfloat16)

    reader_calls: list[tuple[str, int, int, bool]] = []
    orig_stream_reader = streamio.stream_reader

    def spy_stream_reader(stream, par, bs, dev, *args, drop=True, **kwargs):
        reader_calls.append((stream.name, par, bs, drop))
        return orig_stream_reader(stream, par, bs, dev, *args, drop=drop, **kwargs)

    monkeypatch.setattr(streamio, "stream_reader", spy_stream_reader)

    arch = _DummyArch()
    hooks = _DummyHooks()
    recd = _DummyRecd()
    ends.run_mtp_stream(arch, object(), st, 0, 2, "cpu", hooks=hooks, recd=recd)

    assert reader_calls == [("base", 0, 2, False)]
    assert hooks.resets == 3
    assert torch.equal(torch.cat(arch.seen_h, dim=0), expected)
    assert torch.equal(torch.cat(arch.seen_ids, dim=0), ids)
    assert torch.equal(torch.cat(hooks.masks, dim=0), vm[:, :-1] & vm[:, 1:])


def test_run_mtp_stream_drops_page_cache_only_for_pool(tmp_path: Path, monkeypatch):
    """Pool streams drop page cache after reading; base/long stay warm for head_hessian_sums."""
    N, S, D = 2, 4, 8
    ids = torch.arange(N * S, dtype=torch.long).view(N, S)
    st = Stream(tmp_path, "pool", ids, D, torch.bfloat16)
    expected = torch.randn((N, S, D), dtype=torch.bfloat16)
    st.h[1].copy_(expected)
    st.h[1] = _PoisonedTensor((N, S, D), torch.bfloat16)

    drops: list[bool] = []
    orig_stream_reader = streamio.stream_reader

    def spy_stream_reader(stream, par, bs, dev, *args, drop=True, **kwargs):
        drops.append(bool(drop))
        return orig_stream_reader(stream, par, bs, dev, *args, drop=drop, **kwargs)

    monkeypatch.setattr(streamio, "stream_reader", spy_stream_reader)

    arch = _DummyArch()
    hooks = _DummyHooks()
    ends.run_mtp_stream(arch, object(), st, 1, 2, "cpu", hooks=hooks)

    assert drops == [True]
    assert torch.equal(torch.cat(arch.seen_h, dim=0), expected)


def test_run_mtp_stream_sidecar_binding_with_stream_reader(tmp_path: Path):
    """Terminal sidecar binding works across batches when reading through stream_reader."""
    N, S, D = 3, 6, 8
    ids = torch.arange(N * S, dtype=torch.long).view(N, S)
    vm = torch.ones((N, S), dtype=torch.bool)
    st = Stream(tmp_path, "base", ids, D, torch.bfloat16, valid_mask=vm)
    expected = torch.randn((N, S, D), dtype=torch.bfloat16)
    st.h[0].copy_(expected)
    st.h[0] = _PoisonedTensor((N, S, D), torch.bfloat16)

    arch = _DummyArch()
    hooks = _DummyHooks()
    sc_store = _DummySidecarStore("base")
    ends.run_mtp_stream(arch, object(), st, 0, 2, "cpu", hooks=hooks, sidecar_store=sc_store)

    assert sc_store.opened == [("base", 2, 2, "cpu", True)]
    assert [c[0] for c in arch.sidecar_calls] == ["sc-0-6", "sc-1-6"]
    assert all(c[1] == S for c in arch.sidecar_calls)
    assert torch.equal(torch.cat(arch.seen_h, dim=0), expected)


def test_run_mtp_stream_planted_fault_detects_backing_file_corruption(tmp_path: Path):
    """Planted-fault control: mutating the backing stream file causes run_mtp_stream output to diverge."""
    N, S, D = 2, 4, 8
    ids = torch.arange(N * S, dtype=torch.long).view(N, S)
    st = Stream(tmp_path, "base", ids, D, torch.bfloat16)
    expected = torch.ones((N, S, D), dtype=torch.bfloat16)
    st.h[0].copy_(expected)
    st.h[0] = _PoisonedTensor((N, S, D), torch.bfloat16)

    # Plant a single-element fault directly in the backing file on disk.
    raw = bytearray(st.path(0).read_bytes())
    raw[0] ^= 0xFF
    raw[1] ^= 0x7F
    st.path(0).write_bytes(bytes(raw))

    arch = _DummyArch()
    hooks = _DummyHooks()
    ends.run_mtp_stream(arch, object(), st, 0, 2, "cpu", hooks=hooks)

    got = torch.cat(arch.seen_h, dim=0)
    assert not torch.equal(got, expected)


def test_run_mtp_stream_in_memory_fallback():
    """In-memory streams without .path() keep working via direct tensor slicing."""
    N, S, D = 3, 6, 8
    ids = torch.arange(N * S, dtype=torch.long).view(N, S)
    h0 = torch.randn((N, S, D), dtype=torch.bfloat16)

    class _MemStream:
        name = "base"

        def __init__(self) -> None:
            self.ids = ids
            self.h = {0: h0}
            self.valid_mask = None
            self.N = N

    arch = _DummyArch()
    hooks = _DummyHooks()
    ends.run_mtp_stream(arch, object(), _MemStream(), 0, 2, "cpu", hooks=hooks)

    assert hooks.resets == 2
    assert torch.equal(torch.cat(arch.seen_h, dim=0), h0)
    assert torch.equal(torch.cat(arch.seen_ids, dim=0), ids)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/ROCm device")
def test_run_mtp_stream_file_backed_cuda_bit_exact(tmp_path: Path):
    """On CUDA/ROCm, file-backed run_mtp_stream transfers bit-exact data without slicing stream.h."""
    N, S, D = 4, 8, 16
    ids = torch.arange(N * S, dtype=torch.long).view(N, S)
    st = Stream(tmp_path, "base", ids, D, torch.bfloat16)
    expected = torch.randn((N, S, D), dtype=torch.bfloat16)
    st.h[0].copy_(expected)
    st.h[0] = _PoisonedTensor((N, S, D), torch.bfloat16)

    arch = _DummyArch()
    hooks = _DummyHooks()
    ends.run_mtp_stream(arch, object(), st, 0, 2, "cuda:0", hooks=hooks)

    assert torch.equal(torch.cat(arch.seen_h, dim=0), expected)
    assert torch.equal(torch.cat(arch.seen_ids, dim=0), ids)
