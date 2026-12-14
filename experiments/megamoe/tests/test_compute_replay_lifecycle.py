# Copyright (c) 2026, Lu Lu

import numpy as np
import pytest

from api_test_support import Tensor, quantized_backend as quantized_backend, weights
from deep_ep_experimental.megamoe import api


@pytest.fixture
def replay_buffer(backend, monkeypatch):
    class ReplayPlan(backend.ext.Plan):
        def __init__(self, example, *args):
            super().__init__(example, *args)
            self.workspace_tensor = args[-1] if args[-1] is not None else object()
            self.compute_replay_enabled = False
            self.primed = False

        def forward(self, *args):
            if not self.compute_replay_enabled:
                self.primed = True
                return super().forward(*args)
            return args[-1], Tensor([2, 3], "int32")

        def enable_compute_replay(self):
            if not self.primed:
                raise RuntimeError("Compute replay requires a complete priming forward first")
            self.compute_replay_enabled = True

        def disable_compute_replay(self):
            self.compute_replay_enabled = False
            self.primed = False

    monkeypatch.setattr(backend.ext, "Plan", ReplayPlan)
    return backend.buffer


def run_forward(buffer, bs):
    output = Tensor(np.zeros((bs, buffer.hidden)), "bfloat16")
    api.fp8_fp4_mega_moe(output, *weights(), buffer)
    return output.data


def test_switch_restarts_full_forward_of_retained_plan(replay_buffer):
    b = replay_buffer
    b.prepare(17)
    b.retain_prepared_plan()
    retained_plan = b._plan
    assert np.all(run_forward(b, 17) == 3)
    b.enable_compute_replay()
    b.prepare(17)
    assert not run_forward(b, 17).any()

    assert np.all(run_forward(b, 1) == 3)
    b.prepare(17)
    assert b._plan is retained_plan
    with pytest.raises(RuntimeError, match="priming forward"):
        b.enable_compute_replay()
    assert np.all(run_forward(b, 17) == 3)
    b.enable_compute_replay()
    assert not run_forward(b, 17).any()


@pytest.mark.parametrize("capture", [False, True])
def test_late_retention_keeps_borrowed_workspace_exclusive(replay_buffer, monkeypatch, capture):
    b = replay_buffer
    b.prepare(17)
    workspace = b._plan.workspace_tensor
    b.prepare(1)
    assert b._plan.workspace_tensor is workspace
    retained_plan = b._plan

    if capture:
        # Only the caller reports capture. The participating work stream can
        # report differently, so its status must not override the caller's.
        capture_statuses = iter([True])
        monkeypatch.setattr(b, "_stream_is_capturing", lambda: next(capture_statuses, False))
        assert np.all(run_forward(b, 1) == 3)
    else:
        b.retain_prepared_plan()

    b.prepare(17)
    if capture:
        # Graph-captured plans share workspace across BS; only explicit retain_prepared_plan() isolates replay scratch.
        assert b._plan.workspace_tensor is workspace
    else:
        assert b._plan.workspace_tensor is not workspace
    b.prepare(1)
    assert b._plan is retained_plan and b._plan.workspace_tensor is workspace


def test_explicitly_disable_replay_and_reprime_same_batch(replay_buffer):
    b = replay_buffer
    assert np.all(run_forward(b, 17) == 3)
    b.enable_compute_replay()
    assert not run_forward(b, 17).any()

    b.disable_compute_replay()
    with pytest.raises(RuntimeError, match="priming forward"):
        b.enable_compute_replay()
    assert np.all(run_forward(b, 17) == 3)
    b.enable_compute_replay()
    assert not run_forward(b, 17).any()


def test_compute_replay_is_eager_only(replay_buffer, monkeypatch):
    b = replay_buffer
    assert np.all(run_forward(b, 17) == 3)
    monkeypatch.setattr(b, "_stream_is_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="capture"):
        b.enable_compute_replay()
    monkeypatch.setattr(b, "_stream_is_capturing", lambda: False)
    b.enable_compute_replay()
    capture_statuses = iter([True])
    monkeypatch.setattr(b, "_stream_is_capturing", lambda: next(capture_statuses, False))
    with pytest.raises(RuntimeError, match="capture"):
        run_forward(b, 17)


def test_captured_forward_is_not_an_eager_priming_forward(replay_buffer, monkeypatch):
    b = replay_buffer
    b.prepare(17)
    monkeypatch.setattr(b, "_stream_is_capturing", lambda: True)
    assert np.all(run_forward(b, 17) == 3)
    monkeypatch.setattr(b, "_stream_is_capturing", lambda: False)

    with pytest.raises(RuntimeError, match="priming forward"):
        b.enable_compute_replay()
    assert np.all(run_forward(b, 17) == 3)
    b.enable_compute_replay()
    assert not run_forward(b, 17).any()
