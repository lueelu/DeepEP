"""Single-host MESH_PCIE policy over the existing MTE V1/V2 kernels."""

from ..direct import api
from ..._machine import gather_records


def validate_options(options):
    if options.get("udma_schedule", "peer") != "peer":
        raise ValueError("mesh_pcie does not support the UDMA token schedule")


class _MappedMte:
    def _validate_native_mappings(self, group):
        errors = []
        try:
            errors = list(self._native.mte_mapping_errors())
        except Exception as exc:
            errors = [f"mapping query failed (rebuild the native extension): {type(exc).__name__}: {exc}"]
        try:
            records = gather_records(group, errors)
            failures = [(rank, errors) for rank, errors in enumerate(records) if errors]
            if failures:
                raise RuntimeError(f"mesh_pcie MTE mapping check failed collectively: {failures}")
        except Exception as error:
            # No DeepEP operation has launched. Avoid a device/SHMEM barrier on
            # precisely the peer mappings which were rejected or are unknown.
            try:
                self._native.abort_initialization()
            except Exception as cleanup_error:
                error.add_note(f"native initialization cleanup: {cleanup_error}")
            finally:
                self._destroyed = True
                self._native = None
            raise


class Buffer(_MappedMte, api.Buffer):
    pass


class ElasticBuffer(_MappedMte, api.ElasticBuffer):
    pass


def buffer_class(name):
    return {"Buffer": Buffer, "ElasticBuffer": ElasticBuffer}[name]
