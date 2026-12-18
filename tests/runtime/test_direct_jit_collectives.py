"""Real CPU Gloo checks that Direct preparation cannot strand SHMEM peers."""

from datetime import timedelta
from types import SimpleNamespace

import pytest


def _worker(rank, store):
    import torch.distributed as dist
    from deep_ep.backends.direct import buffer, elastic, _jit

    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    calls = {"uid": 0, "constructor": 0, "class_lookup": 0}

    def uid():
        calls["uid"] += 1
        return [7, 8, 9]

    native = SimpleNamespace(get_shmem_bootstrap=lambda _: (0, []), get_shmem_unique_id=uid)

    class Runtime:
        def __init__(self, *args):
            calls["constructor"] += 1

    def native_class(name):
        calls["class_lookup"] += 1
        assert name == "BufferRuntime"
        return Runtime

    def construct(buffer_type=buffer.Buffer, schedule="peer"):
        options = {}
        if schedule == "token":
            options.update(udma_auto_policy=False, udma_schedule="token")
            if buffer_type is elastic.ElasticBuffer:
                options["udma_wqes_per_visit"] = 8
        return buffer_type(
            dist.group.WORLD, num_bytes=2 * 1024 * 1024, transport="udma", explicitly_destroy=True, **options
        )

    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(buffer, "_is_capturing", lambda: False)
            patch.setattr(buffer, "get_global_comm_stream", lambda: object())
            patch.setattr(buffer, "get_native_class", native_class)
            patch.setattr(elastic, "get_native_class", native_class)
            patch.setattr(buffer, "load_native_module", lambda: native)

            def compile_failure(module, transport):
                assert module is native and transport == "udma"
                if rank == 1:
                    raise RuntimeError("simulated Bisheng error")

            patch.setattr(_jit, "prepare", compile_failure)
            for buffer_type in (buffer.Buffer, elastic.ElasticBuffer):
                for schedule in ("peer", "token"):
                    with pytest.raises(RuntimeError, match="failed collectively.*rank 1.*simulated Bisheng"):
                        construct(buffer_type, schedule)
                    assert calls == {"uid": 0, "constructor": 0, "class_lookup": 0}

            # The low-level compatibility entry owns its endpoint and only needs JIT agreement.
            from ascend_deepep import BufferRuntime

            def legacy(transport):
                args = (rank, 2, 1 << 21, transport, False, "tcp://127.0.0.1:19091", False, [], "key", True)
                return BufferRuntime(*args, group=dist.group.WORLD)

            with patch.context() as compat:
                compat.setattr(buffer, "get_native_class", lambda name: Runtime)
                with pytest.raises(RuntimeError, match="failed collectively.*rank 1.*simulated Bisheng"):
                    legacy("udma")
                compat.setattr(_jit, "prepare", lambda *args: None)
                with pytest.raises(ValueError, match="same transport"):
                    legacy("udma" if rank else "mte")
                assert not any(calls.values())

            def load_failure():
                if rank == 1:
                    raise ImportError("old Direct JIT ABI")
                return native

            patch.setattr(buffer, "load_native_module", load_failure)
            patch.setattr(_jit, "prepare", lambda *args: pytest.fail("prepared after peer loader failure"))
            with pytest.raises(RuntimeError, match="native bootstrap failed collectively.*rank 1.*old Direct JIT ABI"):
                construct()
            assert calls == {"uid": 0, "constructor": 0, "class_lookup": 0}

            patch.setattr(buffer, "load_native_module", lambda: native)

            def bad_state(key):
                if rank:
                    raise RuntimeError("bootstrap state unavailable")
                return 0, []

            with patch.context() as failure:
                failure.setattr(native, "get_shmem_bootstrap", bad_state)
                with pytest.raises(RuntimeError, match="rank 1.*bootstrap state unavailable"):
                    construct()
            # Transport and schedule are checked before either rank prepares.
            for transport, schedule in (("mte", "peer"), ("udma", "token")):
                with pytest.raises(ValueError, match="same workspace/transport"):
                    options = (transport, schedule) if rank else ("udma", "peer")
                    buffer._prepare_shmem_bootstrap(
                        dist.group.WORLD, None, rank, 2, 1 << 21, options[0], False, None, udma_schedule=options[1]
                    )
            assert not any(calls.values())
            patch.setattr(_jit, "prepare", lambda *args: None)
            instance = construct()
            assert calls == {"uid": int(rank == 0), "constructor": 1, "class_lookup": 1}
            assert instance.transport == "udma"
            assert isinstance(legacy("udma"), Runtime)
            assert calls == {"uid": int(rank == 0), "constructor": 2, "class_lookup": 2}
    finally:
        dist.destroy_process_group()


def test_direct_jit_failure_admission_with_real_cpu_group(run_gloo_pair):
    run_gloo_pair(_worker)


def test_direct_constructors_block_capture_before_jit_or_bootstrap(monkeypatch):
    torch = pytest.importorskip("torch")
    from deep_ep.backends.direct import buffer, elastic

    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: True), raising=False)
    for cls in (buffer.Buffer, elastic.ElasticBuffer):
        with pytest.raises(RuntimeError, match="outside NPU graph capture"):
            cls(None)
