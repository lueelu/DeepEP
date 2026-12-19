# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Execute public wrappers using CPU storage doubles; this does not simulate the NPU kernel."""

import contextlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from deep_ep_experimental.megamoe import api
from deep_ep_experimental.megamoe.validation import collective_check


class Device(str):
    @property
    def type(self):
        return self.split(":")[0]


DTYPES = dict(
    uint8=np.uint8,
    int8=np.int8,
    int16=np.int16,
    int32=np.int32,
    int64=np.int64,
    float32=np.float32,
    bfloat16=np.float32,
    float8_e4m3fn=np.uint8,
    float8_e8m0fnu=np.uint8,
)


class Tensor:
    def __init__(self, data, dtype, device="npu:0"):
        self.data, self.dtype, self.device = np.asarray(data, dtype=DTYPES[dtype]), dtype, Device(device)
        self.requires_grad = False
        self.streams = []
        self.npu_format = 2
        self._version = 0

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def nbytes(self):
        return self.data.nbytes

    def __getitem__(self, index):
        return Tensor(self.data[index], self.dtype, self.device)

    def view(self, dtype):
        return Tensor(self.data.view(DTYPES[dtype]), dtype, self.device)

    def reshape(self, shape):
        return Tensor(self.data.reshape(shape), self.dtype, self.device)

    def unsqueeze(self, axis):
        result = Tensor(np.expand_dims(self.data, axis), self.dtype, self.device)
        result.npu_format = self.npu_format
        return result

    def squeeze(self, axis):
        return Tensor(self.data.squeeze(axis), self.dtype, self.device)

    def storage_offset(self):
        return (self.data.ctypes.data - self.untyped_storage().data_ptr()) // self.data.itemsize

    def transpose(self, first, second):
        return Tensor(self.data.swapaxes(first, second), self.dtype, self.device)

    def contiguous(self):
        return Tensor(np.ascontiguousarray(self.data), self.dtype, self.device)

    def clone(self):
        return Tensor(self.data.copy(), self.dtype, self.device)

    def is_contiguous(self):
        return self.data.flags.c_contiguous

    def untyped_storage(self):
        base = self.data
        while isinstance(base.base, np.ndarray):
            base = base.base
        return SimpleNamespace(data_ptr=lambda: base.ctypes.data)

    def record_stream(self, stream):
        self.streams.append(stream)

    def cpu(self):
        return self

    def tolist(self):
        return self.data.tolist()

    def add_(self, other):
        self.data += other.data
        self._version += 1
        return self


@pytest.fixture
def backend(monkeypatch):
    events = []

    class Group:
        def __init__(self, size=2):
            self._size = size

        def size(self):
            return self._size

    def gather(output, value, **kwargs):
        output[:] = [value] * len(output)

    dist = SimpleNamespace(ProcessGroup=Group, get_world_size=lambda group: group.size(), all_gather_object=gather)
    torch = SimpleNamespace(
        **{name: name for name in DTYPES},
        Tensor=Tensor,
        device=Device,
        empty=lambda shape, dtype, device: Tensor(np.empty(shape, dtype=DTYPES[dtype]), dtype, device),
        zeros=lambda shape, dtype, device: Tensor(np.zeros(shape), dtype, device),
        empty_like=lambda t, dtype: Tensor(np.empty(t.shape, dtype=DTYPES[dtype]), dtype, t.device),
        distributed=dist,
        inference_mode=lambda _: contextlib.nullcontext(),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", dist)

    def format_cast(t, acl_format, *, customize_dtype, input_dtype):
        # 检查实际传入的协议，不能把所有 format_cast 参数都静默忽略。
        assert t.dtype == "uint8" and acl_format == 29
        assert customize_dtype == "float8_e4m3fn" and input_dtype == "float4_e2m1fn_x2"
        events.append(("format_cast", t))
        t = Tensor(t.data.copy(), t.dtype, t.device)
        t.npu_format = 50  # FP4 打包成 uint8 后，输出码与请求的29不同。
        return t

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            get_npu_format=lambda t: t.npu_format, npu_format_cast=format_cast, float4_e2m1fn_x2="float4_e2m1fn_x2"
        ),
    )
    stream = SimpleNamespace(
        wait_stream=lambda _: events.append("wait"), synchronize=lambda: events.append("synchronize")
    )
    npu = SimpleNamespace(
        current_device=lambda: 0, current_stream=lambda _: stream, stream=lambda _: contextlib.nullcontext()
    )
    monkeypatch.setattr(api, "npu_api", lambda: npu)
    monkeypatch.setattr(api, "require_native", lambda _: SimpleNamespace(megamoe_workspace_address=lambda _: 4096))

    class Runtime:
        def __init__(self, group, capacity, timeout, *, backend="mte"):
            self.device, self.stream, self.native = 0, stream, SimpleNamespace(capacity=capacity)
            self.backend = backend
            self.closed = False

        def ensure_alive(self):
            if self.closed:
                raise RuntimeError("Buffer runtime has been destroyed")

        def close(self):
            events.append("close")
            self.closed = True

    monkeypatch.setattr(api, "_MegaRuntime", Runtime)

    class Plan:
        def __init__(
            self,
            example,
            intermediate,
            topk,
            experts,
            world,
            max_tokens,
            is_a8w4,
            shared_experts,
            ranks_per_node,
            ffts,
            address,
            capacity,
            backend="mte",
            topk_weights_type=0,
        ):
            self.bs, self.workspace_bytes = example.shape[0], 4096
            self.backend = backend
            self.topk_weights_type = topk_weights_type
            self.local_experts = experts
            events.append(("prepare", self.bs))
            events.append(("plan_backend", backend))

        def forward(
            self,
            x,
            scales,
            ids,
            route_weights,
            w1,
            w2,
            s1,
            s2,
            timer,
            shared_w1,
            shared_w2,
            shared_s1,
            shared_s2,
            out,
            generation=0,
            activation_clamp=None,
            routed_table=None,
            shared_table=None,
            shared_is_nz=False,
        ):
            args = (
                x,
                scales,
                ids,
                route_weights,
                w1,
                w2,
                s1,
                s2,
                timer,
                shared_w1,
                shared_w2,
                shared_s1,
                shared_s2,
                out,
                generation,
            )
            events.append(("launch", args))
            events.append(("tables", (routed_table, shared_table, shared_is_nz)))
            events.append(("activation_clamp", activation_clamp))
            output = out if out is not None else Tensor(np.zeros(x.shape), "bfloat16")
            output.data.fill(3)
            if self.backend == "urma" and timer is not None:
                timer.data[-1] = generation
            return output, Tensor(np.arange(self.local_experts) + 2, "int32")

    def buffer_size(*args, backend="mte", topk_weights_type=0):
        events.append(("buffer_size", args, backend))
        return 2 << 20

    ext = SimpleNamespace(
        buffer_size=buffer_size,
        Plan=Plan,
        ffts_config=lambda: 123,
        timer_enabled=True,
        timer_numel=64,
        allocate_timer=lambda example, backend="mte": Tensor(np.zeros(65536 if backend == "urma" else 64), "int64"),
        small_batch_max_tokens=256,
    )
    monkeypatch.setattr(api, "_extension", lambda: ext)
    buffer = api.SymmBuffer(Group(), 4, 17, 2, 1024, 256)
    buffer.topk_idx.data[:] = [0, 1]
    buffer.topk_weights.data[:] = [0.4, 0.6]
    yield SimpleNamespace(buffer=buffer, events=events, ext=ext, dist=dist, group_type=Group)
    buffer.destroy()


@pytest.mark.parametrize("product,world", [("mte", 2), ("urma", 8)])
def test_non_ep32_keeps_upstream_allocation_signature(backend, monkeypatch, product, world):
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", product)
    signatures = {}

    def check(group, stage, error, signature):
        assert error is None
        signatures[stage] = signature

    monkeypatch.setattr(api, "collective_check", check)
    buf = api.SymmBuffer(backend.group_type(world), 16, 512, 2, 1024, 256)
    assert signatures["input allocation"] == ()
    buf.destroy()


@pytest.mark.parametrize("protocol", [None, 2])
def test_ep32_requires_matching_extension_before_allocation(backend, monkeypatch, protocol):
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "ep32")
    if protocol is not None:
        backend.ext.ep32_protocol = protocol
    backend.events.clear()
    with pytest.raises(ValueError, match="configuration failed: rank=0: MegaMoE EP32 protocol mismatch"):
        api.SymmBuffer(backend.group_type(32), 416, 96, 6, 5120, 2304)
    assert not backend.events


def test_ep32_rejects_different_peer_protocol_before_shmem(backend, monkeypatch):
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "ep32")
    ext, core = backend.ext, api.require_native("MegaMoE")
    for field in ("combine_reduce_version", "combine_qps", "dispatch_qps", "dispatch_workers"):
        setattr(ext, field, 1)
        setattr(core, "megamoe_" + field, 1)
    monkeypatch.setattr(api, "require_native", lambda _: core)
    ext.ep32_protocol = 1
    ext._ep32_fixed_batch = lambda *args: 96
    ext._ep32_native_bytes = lambda *args: 0
    ext._ep32_layout = lambda e, b, k, h, protocol: (2048, 128, 1024) if protocol == 1 else None

    def gather(peers, value, **kwargs):
        error, signature = value
        peers[:] = [value] * len(peers)
        if isinstance(signature, tuple) and len(signature) == 4:
            assert signature[0] == 1
            peers[-1] = (error, (2, *signature[1:]))

    monkeypatch.setattr(backend.dist, "all_gather_object", gather)
    monkeypatch.setattr(api, "_MegaRuntime", lambda *a, **kw: pytest.fail("unexpected SHMEM initialization"))
    with pytest.raises(ValueError, match="input allocation: ranks disagree"):
        api.SymmBuffer(backend.group_type(32), 416, 96, 6, 5120, 2304)


def weights():
    prepared = (
        (Tensor(np.zeros((2, 512, 512)), "uint8"), Tensor(np.full((2, 512, 16, 2), 127), "float8_e8m0fnu")),
        (Tensor(np.zeros((2, 1024, 128)), "uint8"), Tensor(np.full((2, 1024, 4, 2), 127), "float8_e8m0fnu")),
    )
    for weight, _ in prepared:
        weight.npu_format = 50
    return prepared


@pytest.mark.parametrize("bf16", [False, True])
def test_public_workflow_output_stats_timer_and_preparation_reuse(backend, bf16):
    b = backend.buffer
    assert b.x.shape == (17, 1024) and b.x.dtype == "float8_e4m3fn"
    assert b.x_sf.shape == (17, 16) and b.x_sf.dtype == "int16"
    assert b.topk_idx.shape == (17, 2) and b.topk_idx.dtype == "int64"
    assert b.topk_weights.shape == (17, 2) and b.topk_weights.dtype == "float32"
    assert not hasattr(b, "allocate_inputs")
    assert not hasattr(b, "prepare")
    assert not hasattr(b, "validate_inputs")
    assert not hasattr(b, "workspace_bytes")
    assert not hasattr(b, "symmetric_buffer_bytes")
    assert b.num_bytes == 2 << 20
    x = Tensor(np.ones((17, 1024)), "bfloat16") if bf16 else None
    y, stats = Tensor(np.zeros((17, 1024)), "bfloat16"), Tensor([7, 11], "int32")
    assert api.fp8_fp4_mega_moe(y, *weights(), b, cumulative_local_expert_recv_stats=stats, x=x) is None
    np.testing.assert_array_equal(y.data, 3)
    np.testing.assert_array_equal(stats.data, [9, 14])
    timer = b.allocate_timer()
    assert not timer.data.any()
    api.fp8_fp4_mega_moe(y, *weights(), b, cumulative_local_expert_recv_stats=stats, x=x, timer=timer)
    np.testing.assert_array_equal(stats.data, [11, 17])
    launches = [event[1] for event in backend.events if isinstance(event, tuple) and event[0] == "launch"]
    assert launches[0][8] is None and launches[1][8] is timer
    assert (launches[0][1] is None) == bf16
    if not bf16:
        assert launches[0][1].dtype == "float8_e8m0fnu" and launches[0][1].shape == (17, 32)
    assert launches[0][-2] is y and launches[1][-2] is y
    assert (
        sum(event == ("prepare", 17) for event in backend.events if isinstance(event, tuple) and event[0] == "prepare")
        == 1
    )
    assert stats.streams == [b._runtime.stream, b._runtime.stream]
    assert b._plan.bs == 17 and b._plan_bs == 17


def test_output_and_stats_aliases_rejected_before_launch(backend):
    b = backend.buffer
    y = Tensor(np.zeros((17, 1024)), "bfloat16")
    aliased_stats = b.topk_weights[0].view("int32")
    with pytest.raises(ValueError, match="alias"):
        api.fp8_fp4_mega_moe(y, *weights(), b, cumulative_local_expert_recv_stats=aliased_stats)
    with pytest.raises(ValueError, match="overlap"):
        api.fp8_fp4_mega_moe(y, *weights(), b, x=y)
    assert not any(isinstance(event, tuple) and event[0] == "launch" for event in backend.events)


def test_symm_buffer_base_reuses_runtime(backend):
    import inspect

    assert "timeout" not in inspect.signature(api.SymmBuffer).parameters
    base = backend.buffer
    y_base = Tensor(np.zeros((17, 1024)), "bfloat16")
    api.fp8_fp4_mega_moe(y_base, *weights(), base)
    derived = api.SymmBuffer(base.group, 4, 8, 2, 1024, 256, base=base)
    try:
        assert derived._runtime is base._runtime
        assert derived.num_bytes == base.num_bytes
        y_derived = Tensor(np.zeros((8, 1024)), "bfloat16")
        api.fp8_fp4_mega_moe(y_derived, *weights(), derived)
        assert derived._plan is not None
    finally:
        derived.destroy()
    # Destroying derived view must not close base's shared runtime.
    assert not base._runtime.closed
    api.fp8_fp4_mega_moe(y_base, *weights(), base)


def test_collective_remote_error_and_bs_mismatch(backend):
    def mismatched(output, value, **kwargs):
        output[:] = [value, (None, 96)]

    backend.dist.all_gather_object = mismatched
    with pytest.raises(ValueError, match="ranks disagree.*rank=1: 96"):
        collective_check(backend.buffer.group, "prepare", None, 17)

    def failed(output, value, **kwargs):
        output[:] = [value, ("out of memory", 17)]

    backend.dist.all_gather_object = failed
    with pytest.raises(ValueError, match="rank=1: out of memory"):
        collective_check(backend.buffer.group, "prepare", None, 17)


def test_timer_disabled_and_destroyed_buffer_fail_explicitly(backend):
    backend.ext.timer_enabled = False
    with pytest.raises(RuntimeError, match="DEEPEP_MEGAMOE_TIMER"):
        backend.buffer.allocate_timer()
    backend.buffer.destroy()
    with pytest.raises(RuntimeError, match="destroyed"):
        api.fp8_fp4_mega_moe(Tensor(np.zeros((17, 1024)), "bfloat16"), *weights(), backend.buffer)


@pytest.mark.parametrize("dtype", ["int8", "uint8"])
def test_fp4_and_packed_e8m0_are_reinterpreted_without_numeric_cast(backend, dtype):
    raw = np.arange(512 * 64, dtype=np.uint8).reshape(1, 512, 64)
    # Distinct row-dependent bytes expose both weight and scale column mismatches.
    row_ids = np.arange(512, dtype=np.uint16)
    raw[0, :, 0] = row_ids % 256
    raw[0, :, 1] = row_ids // 256
    sf = np.empty((1, 512, 4), dtype=np.uint8)
    sf[0, :, 0] = row_ids % 256
    sf[0, :, 1] = row_ids // 256
    sf[0, :, 2:] = np.array([129, 140], dtype=np.uint8)
    pair = Tensor(raw.view(DTYPES[dtype]), dtype), Tensor(sf.view(np.int32), "int32")
    order = np.array([*range(128), *range(256, 384), *range(128, 256), *range(384, 512)])
    prepared = api.transform_weights_for_mega_moe(pair, pair)
    for idx, (weight, scale) in enumerate(prepared):
        rows = order if idx == 0 else np.arange(512)
        np.testing.assert_array_equal(weight.data, raw[:, rows])
        np.testing.assert_array_equal(scale.data, sf[:, rows].reshape(1, 512, 2, 2))
        assert weight.dtype == "uint8" and scale.dtype == "float8_e8m0fnu"
        assert weight.npu_format == 50
    assert sum(isinstance(event, tuple) and event[0] == "format_cast" for event in backend.events) == 3
    planar_weight, planar_scale = prepared[0].select(False)
    np.testing.assert_array_equal(planar_weight.data, raw)
    np.testing.assert_array_equal(planar_scale.data, sf.reshape(1, 512, 2, 2))


def test_shared_2d_preparation_retains_planar_weights_and_int16_scales(backend):
    import inspect

    assert "shared" not in inspect.signature(api.transform_weights_for_mega_moe).parameters
    raw_fp4 = np.arange(512 * 64, dtype=np.uint8).reshape(512, 64)
    sf_bytes = np.arange(512 * 4, dtype=np.uint8).reshape(512, 4)
    sf_i16 = sf_bytes.view(np.int16)
    pair_fp4 = Tensor(raw_fp4.view(np.int8), "int8"), Tensor(sf_i16, "int16")
    for weight, scale in api.transform_weights_for_mega_moe(pair_fp4, pair_fp4):
        np.testing.assert_array_equal(weight.data, raw_fp4)
        np.testing.assert_array_equal(scale.data, sf_bytes.reshape(512, 2, 2))
        assert weight.dtype == "uint8" and scale.dtype == "float8_e8m0fnu"

    raw_fp8 = np.arange(512 * 128, dtype=np.uint8).reshape(512, 128)
    pair_fp8 = Tensor(raw_fp8, "float8_e4m3fn"), Tensor(sf_i16, "int16")
    for weight, scale in api.transform_weights_for_mega_moe(pair_fp8, pair_fp8):
        assert weight is pair_fp8[0]
        np.testing.assert_array_equal(scale.data, sf_bytes.reshape(512, 2, 2))


def test_weight_list_selects_ep32_table_or_stable_planar_stack():
    torch = pytest.importorskip("torch")
    from deep_ep_experimental.megamoe.weights import PreparedWeights

    owner = PreparedWeights.__new__(PreparedWeights)
    owner.shared = owner.list_mode = owner._valid = True
    planar_table = object()
    owner._stacked, owner._tables = {}, {True: object(), False: planar_table}
    owner._records = []
    for base in (1, 3):
        def pair(value):
            return (torch.full((1, 4), value, dtype=torch.uint8).view(torch.float8_e4m3fn),
                    torch.full((1, 2), value, dtype=torch.uint8).view(torch.float8_e8m0fnu))
        owner._records.append((pair(base), pair(base + 4), pair(base + 8)))
    first, _, table = owner.select(True)
    assert table is owner._tables[True] and first is owner._records[0][0]
    first, _, table = owner.select(False)
    assert table is planar_table and first is owner._records[0][2]
    first, _, table = owner.select(True, address_tables=False)
    assert table is None and first[0].view(torch.uint8)[:, 0].tolist() == [9, 11]
    assert first[1].view(torch.uint8)[:, 0].tolist() == [9, 11]
    assert owner.select(True, address_tables=False)[0][0].data_ptr() == first[0].data_ptr()


def test_urma_forwards_routed_and_shared_address_tables_without_stacking(backend, monkeypatch):
    from threading import RLock
    from deep_ep_experimental.megamoe.weights import PreparedWeights, WeightHandle

    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "urma")
    b = api.SymmBuffer(backend.group_type(4), 8, 128, 2, 1024, 256, num_shared_experts=1)
    b.topk_idx = Tensor(np.tile([0, 1], (128, 1)), "int64")
    b.topk_weights = Tensor(np.ones((128, 2)), "float32")
    routed_table = Tensor(np.zeros((4, 2), dtype=np.int64), "int64")
    shared_table = Tensor(np.zeros((4, 1), dtype=np.int64), "int64")
    w1 = (Tensor(np.zeros((1, 512, 512)), "uint8"), Tensor(np.ones((1, 512, 16, 2)), "float8_e8m0fnu"))
    w2 = (Tensor(np.zeros((1, 1024, 128)), "uint8"), Tensor(np.ones((1, 1024, 4, 2)), "float8_e8m0fnu"))
    w1[0].npu_format = w2[0].npu_format = 29

    routed_owner = PreparedWeights.__new__(PreparedWeights)
    routed_owner._lock = RLock()
    routed_owner.shared = False
    routed_owner.list_mode = routed_owner._valid = True
    routed_owner.count = 2
    routed_owner.storage_bases = set()
    routed_owner._stacked = {}
    routed_owner._tables = {True: routed_table, False: object()}
    routed_owner._records = [(w1, w2, w1)]
    routed_owner.l1, routed_owner.l2 = WeightHandle(routed_owner), WeightHandle(routed_owner)

    sw1 = (
        Tensor(np.zeros((1, 512, 1024)), "float8_e4m3fn"),
        Tensor(np.ones((1, 512, 16, 2)), "float8_e8m0fnu"),
    )
    sw2 = (
        Tensor(np.zeros((1, 1024, 256)), "float8_e4m3fn"),
        Tensor(np.ones((1, 1024, 4, 2)), "float8_e8m0fnu"),
    )
    sw1[0].npu_format = sw2[0].npu_format = 2
    shared_owner = PreparedWeights.__new__(PreparedWeights)
    shared_owner._lock = RLock()
    shared_owner.shared = True
    shared_owner.list_mode = shared_owner._valid = True
    shared_owner.is_bf16 = False
    shared_owner.count = 1
    shared_owner.storage_bases = set()
    shared_owner._stacked = {}
    shared_owner._tables = {True: object(), False: shared_table}
    shared_owner._records = [(sw1, sw2, sw1)]
    shared_owner.l1, shared_owner.l2 = WeightHandle(shared_owner), WeightHandle(shared_owner)

    out = Tensor(np.zeros((64, 1024)), "bfloat16")
    x = Tensor(np.ones((64, 1024)), "bfloat16")
    api.fp8_fp4_mega_moe(
        out,
        routed_owner.l1,
        routed_owner.l2,
        b,
        shared_l1_weights=shared_owner.l1,
        shared_l2_weights=shared_owner.l2,
        x=x,
    )
    launched_tables = [e[1] for e in backend.events if isinstance(e, tuple) and e[0] == "tables"][-1]
    assert launched_tables == (routed_table, shared_table, False)
    assert routed_owner._stacked == {} and shared_owner._stacked == {}
    launched_args = [e[1] for e in backend.events if isinstance(e, tuple) and e[0] == "launch"][-1]
    assert launched_args[9] is sw1[0]

    bf16_sw1 = (Tensor(np.zeros((1, 512, 1024)), "bfloat16"), None)
    bf16_sw2 = (Tensor(np.zeros((1, 1024, 256)), "bfloat16"), None)
    bf16_sw1[0].npu_format = bf16_sw2[0].npu_format = 2
    bf16_owner = PreparedWeights.__new__(PreparedWeights)
    bf16_owner._lock = RLock()
    bf16_owner.shared = True
    bf16_owner.list_mode = bf16_owner._valid = bf16_owner.is_bf16 = True
    bf16_owner.count = 1
    bf16_owner.storage_bases = set()
    bf16_owner._stacked = {}
    bf16_owner._tables = {}
    bf16_owner._records = [(bf16_sw1, bf16_sw2, bf16_sw1)]
    bf16_owner.l1, bf16_owner.l2 = WeightHandle(bf16_owner), WeightHandle(bf16_owner)
    api.fp8_fp4_mega_moe(
        out,
        routed_owner.l1,
        routed_owner.l2,
        b,
        shared_l1_weights=bf16_owner.l1,
        shared_l2_weights=bf16_owner.l2,
        x=x,
    )
    launched_tables = [e[1] for e in backend.events if isinstance(e, tuple) and e[0] == "tables"][-1]
    assert launched_tables == (routed_table, None, False)
    launched_args = [e[1] for e in backend.events if isinstance(e, tuple) and e[0] == "launch"][-1]
    assert launched_args[9] is bf16_sw1[0]


@pytest.mark.parametrize("bf16", [False, True])
def test_routed_layout_switches_with_actual_bs_without_hot_path_cast(backend, bf16):
    b = backend.buffer
    b.num_max_tokens_per_rank = 4096
    b.x = Tensor(np.zeros((4096, 1024)), "float8_e4m3fn")
    b.x_sf = Tensor(np.zeros((4096, 16)), "int16")
    b.topk_idx = Tensor(np.tile([0, 1], (4096, 1)), "int64")
    b.topk_weights = Tensor(np.ones((4096, 2)), "float32")
    raw = weights()
    for weight, _ in raw:
        weight.npu_format = 2
    raw[0][0].data[:, :, 0] = np.arange(512, dtype=np.uint16) % 251
    w1, w2 = api.transform_weights_for_mega_moe(*raw)
    # Preparing weights must not share writable storage with the caller's raw scales.
    assert w1.select(False)[1].untyped_storage().data_ptr() != raw[0][1].untyped_storage().data_ptr()
    casts = sum(isinstance(e, tuple) and e[0] == "format_cast" for e in backend.events)
    for bs in (96, 256, 257, 4096, 96):
        output = Tensor(np.zeros((bs, 1024)), "bfloat16")
        x = Tensor(np.ones((bs, 1024)), "bfloat16") if bf16 else None
        api.fp8_fp4_mega_moe(output, w1, w2, b, x=x)
        launch = [e[1] for e in backend.events if isinstance(e, tuple) and e[0] == "launch"][-1]
        selected = w1.select(bs <= 256)
        assert launch[4] is selected[0] and launch[6] is selected[1]
        assert b._plan.bs == 4096  # one plan owns the configured maximum capacity
    assert sum(isinstance(e, tuple) and e[0] == "format_cast" for e in backend.events) == casts
    with pytest.raises(ValueError, match="keep its returned l1 pair intact"):
        api.fp8_fp4_mega_moe(Tensor(np.zeros((257, 1024)), "bfloat16"), tuple(w1), w2, b)


@pytest.mark.parametrize("layout", [True, False])
@pytest.mark.parametrize("index", [0, 1])
def test_prepared_layout_mutation_is_not_silently_cached(backend, layout, index):
    raw = weights()
    for weight, _ in raw:
        weight.npu_format = 2
    w1, _ = api.transform_weights_for_mega_moe(*raw)
    tensor = w1.select(layout)[index]
    tensor.add_(Tensor(np.ones(tensor.shape), tensor.dtype))
    # Even requesting the other layout must fail rather than using an out-of-date copy.
    with pytest.raises(ValueError, match="modified in-place"):
        w1.select(not layout)


def test_fp4_transform_rejects_double_preparation(backend):
    pair = Tensor(np.zeros((1, 256, 64)), "uint8"), Tensor(np.ones((1, 256, 2, 2)), "float8_e8m0fnu")
    pair[0].npu_format = 50
    with pytest.raises(ValueError, match="already converted NZ"):
        api.transform_weights_for_mega_moe(pair, pair)


def test_routed_transform_rejects_incomplete_gate_up_pair(backend):
    pair = Tensor(np.zeros((1, 128, 64)), "uint8"), Tensor(np.ones((1, 128, 2, 2)), "float8_e8m0fnu")
    with pytest.raises(ValueError, match="divisible by 128"):
        api.transform_weights_for_mega_moe(pair, pair)


def test_fp8_weights_remain_nd_without_fp4_format_cast(backend):
    pair = (Tensor(np.zeros((1, 128, 128)), "float8_e4m3fn"), Tensor(np.full((1, 128, 2, 2), 127), "float8_e8m0fnu"))
    for weight, scale in api.transform_weights_for_mega_moe(pair, pair):
        assert weight is pair[0]
        np.testing.assert_array_equal(scale.data, pair[1].data)
    assert not any(isinstance(event, tuple) and event[0] == "format_cast" for event in backend.events)


@pytest.mark.parametrize("weight_format", [29, 50])
def test_prepared_fp4_nz_variants_reach_launch(backend, weight_format):
    w1, w2 = weights()
    w1[0].npu_format = w2[0].npu_format = weight_format
    api.fp8_fp4_mega_moe(Tensor(np.zeros((17, 1024)), "bfloat16"), w1, w2, backend.buffer)
    assert any(isinstance(event, tuple) and event[0] == "launch" for event in backend.events)


@pytest.mark.parametrize("name", ["l1_weights", "l2_weights", "shared_l1_weights", "shared_l2_weights"])
@pytest.mark.parametrize("weight_format", [2, 4, 51, 52, 53, 54])
def test_invalid_fp4_layout_rejected_with_tensor_context_before_launch(backend, name, weight_format):
    b = backend.buffer
    b.num_shared_experts = 2
    pairs = dict(zip(("l1_weights", "l2_weights", "shared_l1_weights", "shared_l2_weights"), (*weights(), *weights())))
    pairs[name][0].npu_format = weight_format
    with pytest.raises(ValueError, match=rf"{name}:.*got format={weight_format}, dtype=uint8, shape="):
        api.fp8_fp4_mega_moe(Tensor(np.zeros((17, 1024)), "bfloat16"), sym_buffer=b, **pairs)
    assert not any(isinstance(event, tuple) and event[0] == "launch" for event in backend.events)


def test_format_cast_returning_nd_fails_at_preparation(backend, monkeypatch):
    monkeypatch.setattr(sys.modules["torch_npu"], "npu_format_cast", lambda t, *a, **k: t)
    pair = (Tensor(np.zeros((1, 256, 64)), "uint8"), Tensor(np.full((1, 256, 2, 2), 127), "float8_e8m0fnu"))
    with pytest.raises(ValueError, match="l1_weights:.*got format=2"):
        api.transform_weights_for_mega_moe(pair, pair)


def test_store_group_public_configuration_and_prepare_without_process_group(backend, monkeypatch):
    from deep_ep._store import StoreGroup

    stages = []
    group = StoreGroup(None, 0, 2, prefix="api-test")

    def gather(value, stage):
        stages.append(stage)
        return [value, value]

    group.all_gather = gather

    def forbidden(*args, **kwargs):
        pytest.fail("Store API accessed a ProcessGroup")

    monkeypatch.setattr(backend.dist, "get_world_size", forbidden)
    monkeypatch.setattr(backend.dist, "all_gather_object", forbidden)
    buffer = api.SymmBuffer(group, 4, 17, 2, 1024, 256)
    buffer.topk_idx.data[:] = [0, 1]
    buffer.topk_weights.data[:] = [0.4, 0.6]
    buffer.destroy()
    assert stages == [
        "check:MegaMoE product selection",
        "check:configuration",
        "check:input allocation",
    ]


def test_bad_capacity_fails_before_launch(backend):
    with pytest.raises(ValueError, match="within the buffer capacity"):
        api.fp8_fp4_mega_moe(Tensor(np.zeros((18, 1024)), "bfloat16"), *weights(), backend.buffer)
    assert not any(isinstance(event, tuple) and event[0] == "launch" for event in backend.events)


def test_plan_allocation_failure_is_retryable(backend):
    plan_type = backend.ext.Plan

    def fail(*args, **kwargs):
        raise RuntimeError("workspace allocation failed")

    backend.ext.Plan = fail
    y = Tensor(np.zeros((17, 1024)), "bfloat16")
    with pytest.raises(RuntimeError, match="workspace allocation failed"):
        api.fp8_fp4_mega_moe(y, *weights(), backend.buffer)
    assert backend.buffer._plan is None and backend.buffer._plan_bs is None
    backend.ext.Plan = plan_type
    api.fp8_fp4_mega_moe(y, *weights(), backend.buffer)
    assert backend.buffer._plan_bs == backend.buffer.num_max_tokens_per_rank


@pytest.mark.parametrize("board,expected", [(0x44, "urma"), (7, "mte"), (3, "mte"), (None, "mte"), (0x6C, "mte")])
def test_megamoe_product_selection(monkeypatch, board, expected):
    from deep_ep_experimental.megamoe import backend as selector
    from deep_ep import _machine

    calls = []
    monkeypatch.setattr(_machine, "physical_device", lambda: 17)
    monkeypatch.setattr(_machine, "board_id", lambda physical: board)
    monkeypatch.setattr(selector, "collective_check", lambda group, stage, error, value: calls.append(value))
    assert selector.select_backend(object()) == expected
    assert calls == [expected]


@pytest.mark.parametrize("board,world,capacity,local,hosts,expected", [
    (0x44, 32, 256, 0, ["a"] * 16 + ["b"] * 16, "ep32"),
    (0x44, 32, 1, 16, ["a"] * 16 + ["b"] * 16, "ep32"),
    (0x44, 32, 256, 16, ["a", "b"] * 16, "urma"),
    (0x44, 32, 256, 0, ["a"] * 32, "urma"),
    (0x44, 32, 257, 16, [], "urma"), (0x44, 16, 96, 16, [], "urma"),
    (0x44, 8, 96, 8, [], "urma"), (0x44, 4, 96, 4, [], "urma"),
    (7, 32, 96, 16, [], "mte"),
])
def test_ep32_selection(backend, monkeypatch, board, world, capacity, local, hosts, expected):
    from deep_ep import _machine
    from deep_ep_experimental.megamoe import backend as selector

    monkeypatch.setattr(_machine, "physical_device", lambda: 0)
    monkeypatch.setattr(_machine, "board_id", lambda _: board)
    def gather(dest, value, **kwargs):
        dest[:] = [value] * world if isinstance(value, tuple) else hosts
    monkeypatch.setattr(backend.dist, "all_gather_object", gather)
    assert selector.select_backend(backend.group_type(world), capacity, local) == expected


def urma_buffer(backend, monkeypatch, *, shared=0):
    from deep_ep_experimental.megamoe import backend as selector

    monkeypatch.setattr(selector, "select_backend", lambda group, *args: "urma")
    # Also cover a module-level imported selector without coupling the test to
    # whether api.py imports the helper locally or at module initialization.
    monkeypatch.setattr(api, "select_backend", lambda group, *args: "urma", raising=False)
    b = api.SymmBuffer(backend.group_type(16), 32, 2048, 2, 256, 256, num_shared_experts=shared)
    b.topk_idx.data[:] = [0, 1]
    b.topk_weights.data[:] = [0.4, 0.6]
    raw = (
        (Tensor(np.zeros((2, 512, 128)), "uint8"), Tensor(np.full((2, 512, 4, 2), 127), "float8_e8m0fnu")),
        (Tensor(np.zeros((2, 256, 128)), "uint8"), Tensor(np.full((2, 256, 4, 2), 127), "float8_e8m0fnu")),
    )
    return b, api.transform_weights_for_mega_moe(*raw)


def test_urma_uses_unified_plan_and_generation_survives_bs_changes(backend, monkeypatch):
    b, (w1, w2) = urma_buffer(backend, monkeypatch)

    def forbidden_readback(*args, **kwargs):
        pytest.fail("Normal forward must not read routing tensors on Host")

    monkeypatch.setattr(Tensor, "cpu", forbidden_readback)
    stats = Tensor([7, 11], "int32")
    generations = []
    plans = []
    casts_before = sum(isinstance(e, tuple) and e[0] == "format_cast" for e in backend.events)
    try:
        assert not hasattr(b, "_urma")
        for bs in (17, 1024, 1025, 2048, 17):
            y = Tensor(np.zeros((bs, 256)), "bfloat16")
            assert api.fp8_fp4_mega_moe(y, w1, w2, b, cumulative_local_expert_recv_stats=stats) is None
            launch = [e[1] for e in backend.events if isinstance(e, tuple) and e[0] == "launch"][-1]
            assert launch[-2] is y
            assert launch[4] is w1.select(True)[0]  # URMA uses fused layout even above the MTE threshold.
            assert isinstance(b._plan, backend.ext.Plan)
            assert b._plan.backend == "urma"
            generations.append(launch[-1])
            plans.append(b._plan)
            np.testing.assert_array_equal(y.data, 3)
        assert generations == [1, 2, 3, 4, 5]
        assert len({id(plan) for plan in plans}) == 1  # generation advances on one reused max-capacity plan.
        np.testing.assert_array_equal(stats.data, [17, 26])
        assert stats.streams == [b._runtime.stream] * 5
        assert sum(isinstance(e, tuple) and e[0] == "format_cast" for e in backend.events) == casts_before
    finally:
        b.destroy()


def test_urma_shared_shapes_reach_same_forward_without_extra_host_interface(backend, monkeypatch):
    import inspect

    b, weights = urma_buffer(backend, monkeypatch, shared=1)
    # Independent shared I=512; routed I=256. Native Plan is responsible for
    # inferring and preparing shared resources from these existing operands.
    sw1 = Tensor(np.zeros((1, 1024, 256)), "float8_e4m3fn")
    ss1 = Tensor(np.full((1, 1024, 4, 2), 127), "float8_e8m0fnu")
    sw2 = Tensor(np.zeros((1, 256, 512)), "float8_e4m3fn")
    ss2 = Tensor(np.full((1, 256, 8, 2), 127), "float8_e8m0fnu")
    y = Tensor(np.zeros((17, 256)), "bfloat16")
    try:
        assert "shared_intermediate_hidden" not in inspect.signature(api.SymmBuffer).parameters
        api.fp8_fp4_mega_moe(y, *weights, b, shared_l1_weights=(sw1, ss1), shared_l2_weights=(sw2, ss2))
        launch = [e[1] for e in backend.events if isinstance(e, tuple) and e[0] == "launch"][-1]
        assert launch[9:13] == (sw1, sw2, ss1, ss2)
        assert b._plan.backend == "urma"
        assert b.num_bytes == 2 << 20
    finally:
        b.destroy()


def test_urma_timer_uses_unified_forward_and_plan_diagnostics(backend, monkeypatch):
    b, weights = urma_buffer(backend, monkeypatch)
    try:
        timer = b.allocate_timer()
        assert timer.data.size > backend.ext.timer_numel
        y = Tensor(np.zeros((17, 256)), "bfloat16")
        api.fp8_fp4_mega_moe(y, *weights, b, timer=timer)
        launch = [e[1] for e in backend.events if isinstance(e, tuple) and e[0] == "launch"][-1]
        assert launch[8] is timer
        assert timer.data[-1] == launch[-1]
        assert not hasattr(b._plan, "diagnostic_timer")
        assert not hasattr(b._plan, "cv_rows")
        assert not hasattr(b, "_urma")
    finally:
        b.destroy()


def test_urma_plan_allocation_failure_poisoned_without_caching_shape(backend, monkeypatch):
    b, weights = urma_buffer(backend, monkeypatch)
    original_plan = backend.ext.Plan
    attempts = []

    def fail(*args, **kwargs):
        attempts.append((args, kwargs))
        raise RuntimeError("URMA workspace allocation failed")

    backend.ext.Plan = fail
    y = Tensor(np.zeros((17, 256)), "bfloat16")
    try:
        with pytest.raises(RuntimeError, match="URMA workspace allocation failed"):
            api.fp8_fp4_mega_moe(y, *weights, b)
        assert b._failure == "URMA workspace allocation failed"
        assert b._plan is None and b._plan_bs is None
        assert len(attempts) == 1
        backend.ext.Plan = original_plan
        with pytest.raises(RuntimeError, match="buffer failed.*restart"):
            api.fp8_fp4_mega_moe(y, *weights, b)
        assert b._plan is None and b._plan_bs is None
        assert len(attempts) == 1
        assert not any(isinstance(e, tuple) and e[0] == "launch" for e in backend.events)
    finally:
        backend.ext.Plan = original_plan
        b.destroy()


def test_activation_clamp_reaches_native_forward(backend):
    y = Tensor(np.zeros((17, 1024)), "bfloat16")
    api.fp8_fp4_mega_moe(y, *weights(), backend.buffer, activation_clamp=0.25)
    assert ("activation_clamp", 0.25) in backend.events
    with pytest.raises(ValueError, match="activation_clamp"):
        api.fp8_fp4_mega_moe(y, *weights(), backend.buffer, activation_clamp=-1)


@pytest.mark.parametrize("mode", [0, 1])
def test_route_weight_mode_reaches_plan(backend, mode):
    b = api.SymmBuffer(backend.group_type(), 4, 17, 2, 1024, 256, topk_weights_type=mode)
    try:
        y = Tensor(np.zeros((17, 1024)), "bfloat16")
        api.fp8_fp4_mega_moe(y, *weights(), b)
        assert b._plan.topk_weights_type == mode
    finally:
        b.destroy()


@pytest.mark.parametrize("mode", [-1, 2, True, 1.0])
def test_invalid_route_weight_mode(backend, mode):
    with pytest.raises((ValueError, TypeError), match="topk_weights_type"):
        api.SymmBuffer(backend.group_type(), 4, 17, 2, 1024, 256, topk_weights_type=mode)


@pytest.mark.parametrize("backend_name", ["mte", "urma"])
def test_continuous_bs_ramp_up_and_down_reuses_single_plan(backend, monkeypatch, backend_name):
    ramp = (1, 2, 16, 128, 255, 256, 257, 512, 1024, 512, 257, 256, 255, 128, 16, 2, 1)
    if backend_name == "urma":
        b, (w1, w2) = urma_buffer(backend, monkeypatch)
        hidden = 256
    else:
        b = api.SymmBuffer(backend.group_type(), 4, 1024, 2, 1024, 256)
        b.topk_idx.data[:] = [0, 1]
        b.topk_weights.data[:] = [0.4, 0.6]
        raw = weights()
        for weight, _ in raw:
            weight.npu_format = 2
        w1, w2 = api.transform_weights_for_mega_moe(*raw)
        hidden = 1024

    try:
        stats = Tensor([0, 0], "int32")
        casts_before = sum(isinstance(e, tuple) and e[0] == "format_cast" for e in backend.events)
        plans = []
        for step, bs in enumerate(ramp, start=1):
            y = Tensor(np.zeros((bs, hidden)), "bfloat16")
            assert api.fp8_fp4_mega_moe(y, w1, w2, b, cumulative_local_expert_recv_stats=stats) is None
            np.testing.assert_array_equal(y.data, 3)
            launch = [e[1] for e in backend.events if isinstance(e, tuple) and e[0] == "launch"][-1]
            assert launch[0].shape == (bs, hidden)
            assert launch[1].dtype == "float8_e8m0fnu" and launch[1].shape == (bs, hidden // 32)
            assert launch[2].dtype == "int64" and launch[2].shape == (bs, 2)
            expected_fused = backend_name == "urma" or bs <= 256
            selected = w1.select(expected_fused)
            assert launch[4] is selected[0] and launch[6] is selected[1]
            assert launch[-1] == step
            plans.append(b._plan)
        assert len({id(p) for p in plans}) == 1
        assert sum(isinstance(e, tuple) and e[0] == "format_cast" for e in backend.events) == casts_before
        np.testing.assert_array_equal(stats.data, [2 * len(ramp), 3 * len(ramp)])
    finally:
        b.destroy()


def test_urma_clos_env_validation_and_consensus(backend, monkeypatch):
    monkeypatch.delenv("DEEPEP_MEGAMOE_URMA_CLOS", raising=False)
    b0, (w1, w2) = urma_buffer(backend, monkeypatch)
    try:
        assert b0._urma_clos is False
        monkeypatch.setenv("DEEPEP_MEGAMOE_URMA_CLOS", "1")
        with pytest.raises(ValueError, match="DEEPEP_MEGAMOE_URMA_CLOS"):
            api.SymmBuffer(b0.group, 32, 128, 2, 256, 256, base=b0)
        y = Tensor(np.zeros((16, 256)), "bfloat16")
        with pytest.raises(ValueError, match="DEEPEP_MEGAMOE_URMA_CLOS changed"):
            api.fp8_fp4_mega_moe(y, w1, w2, b0)
    finally:
        b0.destroy()

    monkeypatch.setenv("DEEPEP_MEGAMOE_URMA_CLOS", "0")
    b_zero, _ = urma_buffer(backend, monkeypatch)
    try:
        assert b_zero._urma_clos is False
    finally:
        b_zero.destroy()

    monkeypatch.setenv("DEEPEP_MEGAMOE_URMA_CLOS", " 1 ")
    b1, _ = urma_buffer(backend, monkeypatch)
    try:
        assert b1._urma_clos is True
    finally:
        b1.destroy()

    monkeypatch.setenv("DEEPEP_MEGAMOE_URMA_CLOS", "invalid")
    with pytest.raises(ValueError, match="DEEPEP_MEGAMOE_URMA_CLOS must be 0 or 1"):
        urma_buffer(backend, monkeypatch)

    monkeypatch.setenv("DEEPEP_MEGAMOE_URMA_CLOS", "1")
    orig_gather = backend.dist.all_gather_object

    def disagree(dest, value, **kwargs):
        other = (value[0], value[1][:-1] + (False,)) if isinstance(value[1], tuple) else value
        dest[:] = [value, other] + [value] * (len(dest) - 2)

    backend.dist.all_gather_object = disagree
    try:
        with pytest.raises(ValueError, match="ranks disagree"):
            urma_buffer(backend, monkeypatch)
    finally:
        backend.dist.all_gather_object = orig_gather
