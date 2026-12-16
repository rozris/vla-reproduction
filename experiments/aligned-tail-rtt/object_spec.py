"""Object-only plans. No model, simulator, or accelerator imports."""
from tail_spec import OBJECT_SCHEMAS, P50_SCHEMAS, QUEUE_SCHEMAS, FIXED, CAL, CAL50, K, check, digest

SCHEMAS = OBJECT_SCHEMAS
SERIAL, DUAL = SCHEMAS
SUITE = "libero_object"
MODES = ("sync_k", "tail_a", "tail_b", "fifo_k", "sync_d", "head_d")


def modes(head):
    check(type(head) is bool, "explicit head flag")
    return MODES if head else MODES[:-1]


def treatment(name):
    check(name in MODES, "unknown diagnostic")
    if name in ("sync_k", "sync_d"):
        return FIXED, 0
    return (CAL if name == "tail_a" else CAL50), 50


def allocation(devices, schema):
    from unified_design import GPU
    check(schema in QUEUE_SCHEMAS and set(devices) == set(K), "allocation models")
    for dev in devices.values():
        i = dev["index"]
        check(type(i) is int and i in GPU and GPU[i] == (dev["uuid"], dev["pci"]), "allocation UUID/PCI")
    if schema in P50_SCHEMAS:
        check({m:d["index"] for m,d in devices.items()}=={"openvla_oft":0,"pi05":1},"p50 allocation")
    if schema == DUAL:
        for field in ("index", "uuid", "pci"):
            check(len({d[field] for d in devices.values()}) == 2, "duplicate "+field)
    return digest(dict(schema=schema, devices=devices))


def binding(pr):
    model = pr["model"]
    peer, = set(K)-{model}
    check(pr["peer_model"]==peer and pr["allocation_sha"]==allocation(
        {model:pr["device"],peer:pr["peer_device"]},pr["experiment"]), "peer allocation")
    modes(pr["with_head"])
