from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.moe_overlap.config import Config
from benchmarks.moe_overlap.environment import compute_stream_limit


@pytest.mark.parametrize("value", [-1, True, 1.5, "56"])
def test_invalid_compute_limit(value):
    with pytest.raises(ValueError, match="compute_vector_cores"):
        Config(compute_vector_cores=value).validate()


def test_default_does_not_depend_on_stream_limit_api():
    with compute_stream_limit(None, None) as policy:
        assert policy is None


@pytest.mark.parametrize("cap", [0, 56])
def test_core_experiment_restores_state_after_body_failure(cap):
    initial = dict(cube_core_num=32, vector_core_num=64)
    effective = {**initial, "vector_core_num": cap or 64}
    stream = SimpleNamespace(stream_id=7)
    npu = Mock()
    npu.Stream.return_value = stream
    npu.stream.return_value = nullcontext()
    npu.config = SimpleNamespace(allow_internal_format=True)
    npu.get_stream_limit.side_effect = [initial, effective]
    module = SimpleNamespace(npu=npu, _C=Mock())
    module._C._npu_getOption.return_value = b"enable"
    with pytest.raises(RuntimeError, match="body failure"):
        with compute_stream_limit(module, cap) as policy:
            assert not npu.config.allow_internal_format
            assert policy["effective"] == effective
            raise RuntimeError("body failure")
    assert npu.config.allow_internal_format
    if cap:
        npu.set_stream_limit.assert_called_once_with(stream, vector_num=cap)
        npu.reset_stream_limit.assert_called_once_with(stream)
    else:
        npu.set_stream_limit.assert_not_called()


def test_failed_readback_rejects_run_and_resets_limit():
    module = Mock()
    module._C._npu_getOption.return_value = b"disable"
    module.npu.stream.return_value = nullcontext()
    module.npu.get_stream_limit.return_value = dict(cube_core_num=32, vector_core_num=64)
    with pytest.raises(RuntimeError, match="Unexpected compute stream limits"):
        with compute_stream_limit(module, 56):
            pytest.fail("Timing must start only after a valid readback")
    module.npu.reset_stream_limit.assert_called_once()
