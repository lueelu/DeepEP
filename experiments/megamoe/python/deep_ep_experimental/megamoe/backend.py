# Copyright (c) 2026, Lu Lu
# Modified by SimpleBrightMan 2026

"""Internal MegaMoE product selection; public signatures remain in api.py."""

from deep_ep._runtime import _host_boot_id
from deep_ep._store import StoreGroup
from .validation import collective_check


def _two_hosts(group):
    host = _host_boot_id()
    if isinstance(group, StoreGroup):
        hosts = group.all_gather(host, "MegaMoE EP32 rank placement")
    else:
        import torch.distributed as dist
        hosts = [None] * group.size()
        dist.all_gather_object(hosts, host, group=group)
    return bool(hosts[0] and hosts[16] and hosts[0] != hosts[16]
                and hosts == [hosts[0]] * 16 + [hosts[16]] * 16)


def select_backend(group, capacity=None, ranks_per_node=0):
    import os

    override = os.environ.get("DEEPEP_MEGAMOE_BACKEND", "").strip().lower()
    if override in ("urma", "mte", "ep32"):
        selected = override
        collective_check(group, "MegaMoE product selection", None, selected)
        return selected
    # Product identity is distinct from fabric topology. Unknown products keep
    # the MTE entry; its existing shape/platform/peer checks still apply.
    try:
        from deep_ep._machine import board_id, physical_device

        product = board_id(physical_device())
    except Exception:
        product = None
    # Board 0x44 identifies the UBX product; its implementation uses URMA.
    selected = "urma" if product == 0x44 else "mte"
    if (selected == "urma" and ranks_per_node in (0, 16) and type(capacity) is int
            and 0 < capacity <= 256 and group.size() == 32):
        selected = "ep32"
    collective_check(group, "MegaMoE product selection", None, selected)
    if selected == "ep32" and not _two_hosts(group):
        return "urma"
    return selected
