"""Software import and API checks. Does not select a device or allocate NPU tensors."""

from contextlib import ExitStack, contextmanager
import importlib
import importlib.metadata as md
import importlib.util
import inspect
import json
from pathlib import Path

from .config import REFERENCE_DEEPEP_REVISION


def check_software_environment(config):
    result = dict(
        scope="software_import_and_API_only_not_NPU_validation",
        packages={},
        imports={},
        device_nodes=[str(p) for p in Path("/dev").glob("davinci[0-9]*")],
        NPU_operations_executed=False,
        api=config.api,
        reference_deepep_revision=REFERENCE_DEEPEP_REVISION,
        revision_verification="NOT_PROVEN_BY_IMPORT; retain wheel/source build evidence",
    )
    for name in ("torch", "torch-npu", "ascend-deepep"):
        try:
            result["packages"][name] = md.version(name)
        except md.PackageNotFoundError:
            result["packages"][name] = None
    modules = {}
    for name in ("torch", "torch_npu", "deep_ep"):
        try:
            module = importlib.import_module(name)
            modules[name] = module
            result["imports"][name] = dict(ok=True, path=module.__file__)
        except Exception as exc:
            result["imports"][name] = dict(ok=False, error_type=type(exc).__name__, error=str(exc))
    checks = {}
    if "torch_npu" in modules and "torch" in modules:
        try:
            schema = str(modules["torch"].ops.npu.npu_grouped_matmul.default._schema)
            result["gmm_schema"] = schema
            checks["gmm_keywords"] = all(
                k in schema for k in ("group_list", "split_item", "group_type", "group_list_type")
            )
        except Exception as exc:
            checks["gmm_keywords"] = False
            result["gmm_error"] = str(exc)
    if "deep_ep" in modules:
        root = Path(modules["deep_ep"].__file__).parent
        build_info = root / "_build_info.json"
        if build_info.is_file():
            try:
                result["deep_ep_build_info"] = json.loads(build_info.read_text())
            except (OSError, ValueError) as exc:
                result["build_info_error"] = str(exc)
        try:
            direct_url = md.distribution("ascend-deepep").read_text("direct_url.json")
            if direct_url:
                result["deep_ep_install_origin"] = json.loads(direct_url)
        except (md.PackageNotFoundError, OSError, ValueError):
            pass
        try:
            module = importlib.import_module(
                "deep_ep.backends.direct.buffer"
                if config.api == "v1_global_clos"
                else "deep_ep.backends.direct.elastic"
            )
            cls = getattr(module, "Buffer" if config.api == "v1_global_clos" else "ElasticBuffer")
            result["signatures"] = {
                key: str(inspect.signature(getattr(cls, key)))
                for key in ("__init__", "capture", "dispatch", "combine", "destroy")
            }
            dispatch = inspect.signature(cls.dispatch).parameters
            combine = inspect.signature(cls.combine).parameters
            needed = (
                {"previous_event", "async_finish"}
                if config.api == "v1_global_clos"
                else {"previous_event", "async_with_compute_stream", "do_expand", "do_cpu_sync"}
            )
            checks["dispatch_contract"] = (needed | {"allocate_on_comm_stream"}) <= set(dispatch)
            checks["combine_contract"] = {
                "previous_event",
                "allocate_on_comm_stream",
                "async_finish" if config.api == "v1_global_clos" else "async_with_compute_stream",
            } <= set(combine)
            if config.api == "v2_elastic":
                checks["dispatch_core_control"] = "num_sms" in dispatch
                if config.combine_num_sms or config.reduce_num_sms:
                    checks["combine_reduce_core_controls"] = {"combine_num_sms", "reduce_num_sms"} <= set(combine)
        except Exception as exc:
            checks["api_contract"] = False
            result["api_error"] = str(exc)
    spec = importlib.util.find_spec("pointer_gmm")
    result["pointer_gmm"] = dict(
        required=config.wgrad_backend == "pointer", available=spec is not None, path=spec.origin if spec else None
    )
    if config.wgrad_backend == "pointer":
        checks["pointer_available"] = spec is not None
    result["checks"] = checks
    result["software_checks_passed"] = (
        all(r["ok"] for r in result["imports"].values()) and bool(checks) and all(checks.values())
    )
    result["NPU_validation"] = "NOT_RUN; visible device nodes alone would not prove usability"
    return result


@contextmanager
def compute_stream_limit(torch_npu, requested):
    """Isolate an optional vector-core experiment on its own compute stream."""
    if requested is None:
        yield None
        return

    npu = torch_npu.npu
    # The eager stream-limit API requires public tensor formats. Restore the
    # process setting after both the capped run and its uncapped control.
    initial_format = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    if initial_format not in (b"enable", b"disable"):
        raise RuntimeError(f"Unknown ALLOW_INTERNAL_FORMAT setting: {initial_format!r}")
    with ExitStack() as scope:
        if initial_format == b"enable":
            npu.config.allow_internal_format = False
            scope.callback(setattr, npu.config, "allow_internal_format", True)
        stream = npu.Stream()
        scope.enter_context(npu.stream(stream))
        initial = npu.get_stream_limit(stream)
        if requested > initial["vector_core_num"]:
            raise ValueError(f"Requested {requested} vector cores; available: {initial}")
        effective = initial
        if requested:
            scope.callback(npu.reset_stream_limit, stream)
            npu.set_stream_limit(stream, vector_num=requested)
            effective = npu.get_stream_limit(stream)
            if effective != {**initial, "vector_core_num": requested}:
                raise RuntimeError(f"Unexpected compute stream limits after requesting {requested}: {effective}")
        yield dict(requested=requested, initial=initial, effective=effective, stream_id=stream.stream_id)
