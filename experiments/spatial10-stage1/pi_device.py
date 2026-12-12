"""Physical H100 allocation, independent of policy sampling and condition identity."""
import ctypes as ct
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import uuid

import paths
from batch import check
from inventory import read,sha
from oft_preflight import UUID

OFT_RUN="time-alignment-future-RAPqPa1u"
OFT_PLAN="ef2e05d3f18cdbf44381298c556e7e7567b2a5b643020042eeaa1e8799f7b03c"


def pci(s):
    domain,bus,slot=s.lower().split(":")
    check(re.fullmatch(r"[0-9a-f]{4,8}",domain) and re.fullmatch(r"[0-9a-f]{2}",bus)
          and re.fullmatch(r"[0-9a-f]{2}\.[0-7]",slot),"PCI format")
    return f"{int(domain,16):04x}:{bus}:{slot}"


def discover(index,expected):
    check(index in (0,1),"physical GPU")
    row=subprocess.check_output(["nvidia-smi","-i",str(index),
          "--query-gpu=index,uuid,pci.bus_id,name,compute_cap,driver_version","--format=csv,noheader,nounits"],text=True)
    number,uid,bus,name,cc,driver=map(str.strip,row.strip().split(","))
    check(int(number)==index and uid==expected and uid=="GPU-"+str(uuid.UUID(uid.removeprefix("GPU-")))
          and (uid==UUID)==(index==0),"physical GPU index/UUID mismatch")
    check(name=="NVIDIA H100 NVL" and cc=="9.0","expected H100 NVL sm90")
    return dict(index=index,uuid=uid,pci=pci(bus),name=name,compute=cc,driver=driver)


def oft_active(runs,allocation=None):
    active=[]
    for lock in runs.glob("time-alignment-*/study/runner.lock"):
        with lock.open() as f:
            try:fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
            except BlockingIOError:
                root=lock.parent
                check(allocation is not None and allocation["index"]==1 and allocation["uuid"]!=UUID,
                      "OFT running on GPU0; same-device run or large report refused")
                check(root.parent.name==OFT_RUN and sha(root/"plan.json")==OFT_PLAN,"unknown active OFT plan")
                plan=read(root/"plan.json")
                a=read(root/"approval.json")
                check(plan["gpu"]==UUID and plan["scope"]==["openvla_oft"] and
                      a["schema"]=="priority-approval-v1" and a["plan_sha256"]==OFT_PLAN and
                      a["subject"].strip(),"OFT GPU0 approval mismatch")
                active.append(OFT_PLAN)
    return active


def environment(device,base):
    folder=base/"private"
    folder.mkdir(mode=0o700,exist_ok=True)
    return dict(CUDA_VISIBLE_DEVICES=device["uuid"],CUDA_DEVICE_ORDER="PCI_BUS_ID",
                TMPDIR=str(folder),CUDA_CACHE_PATH=str(folder/"cuda"),NUMBA_CACHE_DIR=str(folder/"numba"),
                MPLCONFIGDIR=str(folder/"mpl"),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_DATASETS_OFFLINE="1")


def cuda(device):
    check(os.environ["CUDA_VISIBLE_DEVICES"]==device["uuid"] and os.environ["CUDA_DEVICE_ORDER"]=="PCI_BUS_ID",
          "CUDA isolation")
    lib=ct.CDLL("libcuda.so.1")
    n=ct.c_int()
    dev=ct.c_int()
    bus=ct.create_string_buffer(32)
    uid=ct.create_string_buffer(16)
    version=ct.c_int()
    check(lib.cuInit(0)==0 and lib.cuDeviceGetCount(ct.byref(n))==0 and n.value==1 and
          lib.cuDeviceGet(ct.byref(dev),0)==0 and lib.cuDeviceGetPCIBusId(bus,32,dev)==0 and
          lib.cuDeviceGetUuid(uid,dev)==0 and lib.cuDriverGetVersion(ct.byref(version))==0,"CUDA driver API")
    check(pci(bus.value.decode())==device["pci"] and "GPU-"+str(uuid.UUID(bytes=uid.raw))==device["uuid"],
          "logical CUDA 0 maps to wrong physical device")
    return dict(device=device,logical=0,driver_api=version.value)


def jax_proof(device,jax):
    evidence=cuda(device)
    gpu,=jax.devices("gpu")
    check(gpu.id==0 and gpu.device_kind==device["name"],"JAX GPU mismatch")
    from importlib.metadata import version
    evidence.update(jax=jax.__version__,jaxlib=version("jaxlib"),jax_id=gpu.id,
                    platform_version=gpu.client.platform_version)
    # Record the loaded CUDA runtime when dynamically linked. Do not load an unrelated toolkit.
    runtimes={line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
              if "/libcudart.so" in line and line.split()[-1].startswith("/")}
    check(len(runtimes)<=1,"ambiguous loaded CUDA runtime")
    evidence["cuda_runtime"]=None
    if runtimes:
        api=ct.c_int()
        check(ct.CDLL(runtimes.pop()).cudaRuntimeGetVersion(ct.byref(api))==0,"CUDA runtime query")
        evidence["cuda_runtime"]=api.value
    return evidence


def matches_target(device,identity):
    uid,bus=identity
    if uid!=device["uuid"] and bus!=device["pci"]:
        return False
    check(uid in (None,device["uuid"]) and bus in (None,device["pci"]),"conflicting EGL identity")
    return True


def select(device,identities):
    matches=[i for i,identity in enumerate(identities) if matches_target(device,identity)]
    check(len(matches)==1,"EGL UUID/DRM PCI cannot uniquely identify target; no ordinal fallback")
    index,=matches
    return index


def log_egl(event,**data):
    print(json.dumps(dict(egl_event=event,**data),sort_keys=True),flush=True)


def query_nv(attrib,handle,get_error):
    value=ct.c_ssize_t(-1)  # EGLAttrib is pointer-sized
    ok=attrib(handle,0x323A,ct.byref(value))
    return dict(ok=ok,handle=value.value,error=hex(get_error()))


def nv_identity(handle,device,lib):
    # EGL_CUDA_DEVICE_NV returns a CUdevice, not an EGL index or nvidia-smi index.
    # Only query metadata on the single UUID-isolated visible device.
    visible=ct.c_int(-1)
    rc=lib.cuDeviceGet(ct.byref(visible),0)
    log_egl("cuDeviceGet",logical=0,rc=rc,visible_handle=visible.value,egl_cuda_handle=handle)
    check(rc==0 and handle==visible.value and handle>=0,"EGL CUDA handle outside visible allocation")
    uid=ct.create_string_buffer(16)
    bus=ct.create_string_buffer(32)
    a=lib.cuDeviceGetUuid(uid,ct.c_int(handle))
    b=lib.cuDeviceGetPCIBusId(bus,32,ct.c_int(handle))
    log_egl("cuda_identity",uuid_rc=a,pci_rc=b,uuid_hex=uid.raw.hex(),pci=bus.value.decode())
    check(a==b==0,"unresolved EGL CUDA handle")
    identity=("GPU-"+str(uuid.UUID(bytes=uid.raw)),pci(bus.value.decode()))
    check(identity==(device["uuid"],device["pci"]),"EGL CUDA device differs from allocation")
    return identity


def merge_identity(uid,bus,nv):
    if nv is None:return uid,bus
    check(uid in (None,nv[0]) and bus in (None,nv[1]),"conflicting EGL UUID/DRM/CUDA identities")
    return nv


def resolve(device,records,lib):
    candidates=[]
    for index,row in enumerate(records):
        bus=None
        attr=row.get("nv",{})
        uid=row.get("uuid")
        try:
            for info in row["drm"]:
                value=Path(info.get("sysfs","")).name
                if ":" in value:
                    check(bus in (None,pci(value)),"ambiguous DRM device")
                    bus=pci(value)
            nv=nv_identity(attr["handle"],device,lib) if attr.get("ok") else None
            identity=merge_identity(uid,bus,nv)
            # Check even lower-priority aliases before accepting a CUDA match.
            match=matches_target(device,identity)
        except ValueError as exc:
            log_egl("candidate_rejected",index=index,record=row,reason=str(exc))
            raise
        candidates.append(dict(index=index,egl_uuid=uid,drm_pci=bus,nv_query=attr,
                               verified_cuda=nv,identity=identity,match=match))

    verified=[c["index"] for c in candidates if c["verified_cuda"] is not None and c["match"]]
    method="nv_cuda" if verified else "uuid_drm"
    try:
        if verified:
            check(len(verified)==1,"multiple verified EGL_NV_device_cuda candidates")
            chosen,=verified
        else:
            chosen=select(device,[c["identity"] for c in candidates])
    except ValueError as exc:
        log_egl("selection_failed",method=method,candidates=candidates,reason=str(exc))
        raise
    for candidate in candidates:
        if candidate["index"]==chosen:
            candidate["decision"]="selected_"+method
        elif candidate["match"]:
            candidate["decision"]="same_gpu_alias_without_verified_cuda"
        else:
            candidate["decision"]="no_target_match"
    log_egl("selection",method=method,chosen=chosen,candidates=candidates)
    return chosen,candidates[chosen]["identity"]


class Display:
    """Resolve EGL devices without initializing displays on any candidate."""
    def __init__(self,device):
        self.cuda=cuda(device)
        log_egl("isolated_cuda",**self.cuda)
        self.lib=ct.CDLL("libEGL.so.1")
        self.lib.eglGetProcAddress.restype=ct.c_void_p
        def proc(name,result,*args):
            addr=self.lib.eglGetProcAddress(name.encode())
            check(addr,"missing "+name)
            return ct.CFUNCTYPE(result,*args)(addr)
        P,I=ct.c_void_p,ct.c_int
        query=proc("eglQueryDevicesEXT",I,I,ct.POINTER(P),ct.POINTER(I))
        strings=proc("eglQueryDeviceStringEXT",ct.c_char_p,P,I)
        self.display=proc("eglQueryDisplayAttribEXT",I,P,I,ct.POINTER(ct.c_ssize_t))
        devices=(P*64)()
        count=I()
        ok=query(64,devices,ct.byref(count))
        log_egl("eglQueryDevicesEXT",ok=ok,count=count.value,error=hex(self.lib.eglGetError()))
        check(ok and 0<count.value<64,"EGL enumeration")
        records=[]
        for i,handle in enumerate(devices[:count.value]):
            raw=strings(handle,0x3055)
            extensions=(raw or b"").decode().split()
            row=dict(index=i,extensions=extensions,extensions_error=hex(self.lib.eglGetError()),drm=[])
            if "EGL_NV_device_cuda" in extensions:
                attrib=proc("eglQueryDeviceAttribEXT",I,P,I,ct.POINTER(ct.c_ssize_t))
                row["nv"]=query_nv(attrib,handle,self.lib.eglGetError)
            if "EGL_EXT_device_persistent_id" in extensions:
                binary=proc("eglQueryDeviceBinaryEXT",I,P,I,I,P,ct.POINTER(I))
                data=ct.create_string_buffer(16)
                length=I()
                ok=binary(handle,0x335C,16,data,ct.byref(length))
                row["binary"]=dict(ok=ok,length=length.value,hex=data.raw.hex(),error=hex(self.lib.eglGetError()))
                if ok and length.value==16:
                    row["uuid"]="GPU-"+str(uuid.UUID(bytes=data.raw))
            for ext,attr in (("EGL_EXT_device_drm",0x3233),("EGL_EXT_device_drm_render_node",0x3377)):
                if ext not in extensions:continue
                node=strings(handle,attr)
                info=dict(attribute=hex(attr),node=node.decode() if node else None,error=hex(self.lib.eglGetError()))
                if node:
                    link=Path("/sys/class/drm")/Path(node.decode()).name/"device"
                    if link.exists():info["sysfs"]=str(link.resolve())
                row["drm"].append(info)
            records.append(row)
            log_egl("device",**row)
        self.index,self.identity=resolve(device,records,ct.CDLL("libcuda.so.1"))
        self.handle=devices[self.index]
        self.record=records[self.index]
        log_egl("selected",enumeration=self.index,identity=self.identity)
        # robosuite 1.4.1 checks ordinal membership in CUDA_VISIBLE_DEVICES at import.
        # Import with UUID isolation intact; its EGL factory reads the index at context creation.
        check("MUJOCO_EGL_DEVICE_ID" not in os.environ,"inherited EGL override")
        from robosuite.utils import binding_utils
        from robosuite.renderers.context import egl_context
        check(binding_utils.GLContext is egl_context.EGLGLContext and egl_context.EGL_DISPLAY is None,
              "expected uninitialized robosuite EGL renderer")
        self.bind(egl_context.EGL.eglQueryDevicesEXT())

    def bind(self,devices):
        indices=[i for i,d in enumerate(devices) if ct.cast(d,ct.c_void_p).value==self.handle]
        check(len(indices)==1,"selected EGL device missing or ambiguous in MuJoCo")
        self.index=indices[0]
        log_egl("robosuite_binding",index=self.index)
        os.environ["MUJOCO_EGL_DEVICE_ID"]=str(self.index)

    def current(self,world):
        world.sim._render_context_offscreen.gl_ctx.make_current()
        return self.current_context()

    def current_context(self):
        self.lib.eglGetCurrentDisplay.restype=ct.c_void_p
        d=self.lib.eglGetCurrentDisplay()
        handle=ct.c_ssize_t()
        ok=self.display(d,0x322C,ct.byref(handle)) if d else 0
        log_egl("eglQueryDisplayAttribEXT",ok=ok,matched=handle.value==self.handle,
                error=hex(self.lib.eglGetError()))
        check(d and ok and handle.value==self.handle,
              "active MuJoCo EGL display differs from approved device")
        return dict(cuda=self.cuda,egl_index=self.index,identification=getattr(self,"record",None),uuid=self.identity[0],pci=self.identity[1],current=True)


def audit(device,renderer,model):
    check(model["device"]==renderer["cuda"]["device"]==device and model["logical"]==model["jax_id"]==
          renderer["cuda"]["logical"]==0 and model["driver_api"]==renderer["cuda"]["driver_api"] and
          model["jax"] and model["platform_version"] and renderer["current"] is True and renderer["egl_index"]>=0,
          "GPU evidence mismatch")
    select(device,[(renderer["uuid"],renderer["pci"])])


active_display=None


def activate(device):
    global active_display
    active_display=Display(device)
