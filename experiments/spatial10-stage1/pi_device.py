"""Physical H100 allocation, independent of policy sampling and condition identity."""
import ctypes as ct
import fcntl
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


def select(device,identities):
    matches=[]
    for index,(uid,bus) in enumerate(identities):
        if uid==device["uuid"] or bus==device["pci"]:
            check(uid in (None,device["uuid"]) and bus in (None,device["pci"]),"conflicting EGL identity")
            matches.append(index)
    check(len(matches)==1,"EGL UUID/DRM PCI cannot uniquely identify target; no ordinal fallback")
    return matches[0]


class Display:
    """Use EXT device UUID or a DRM sysfs PCI link. Never initialize a candidate display."""
    def __init__(self,device):
        self.cuda=cuda(device)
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
        check(query(64,devices,ct.byref(count)) and 0<count.value<64,"EGL enumeration")
        identities=[]
        for handle in devices[:count.value]:
            extensions=(strings(handle,0x3055) or b"").split()
            uid=bus=None
            if b"EGL_EXT_device_persistent_id" in extensions:
                binary=proc("eglQueryDeviceBinaryEXT",I,P,I,I,P,ct.POINTER(I))
                data=ct.create_string_buffer(16)
                length=I()
                if binary(handle,0x335C,16,data,ct.byref(length)) and length.value==16:
                    uid="GPU-"+str(uuid.UUID(bytes=data.raw))
            for ext,attr in ((b"EGL_EXT_device_drm",0x3233),(b"EGL_EXT_device_drm_render_node",0x3377)):
                node=strings(handle,attr) if ext in extensions else None
                if node:
                    link=Path("/sys/class/drm")/Path(node.decode()).name/"device"
                    if link.exists():
                        value=link.resolve().name
                        if ":" in value:
                            check(bus in (None,pci(value)),"ambiguous DRM device")
                            bus=pci(value)
            identities.append((uid,bus))
        self.index=select(device,identities)
        self.identity=identities[self.index]
        self.handle=devices[self.index]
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
        os.environ["MUJOCO_EGL_DEVICE_ID"]=str(self.index)

    def current(self,world):
        world.sim._render_context_offscreen.gl_ctx.make_current()
        self.lib.eglGetCurrentDisplay.restype=ct.c_void_p
        d=self.lib.eglGetCurrentDisplay()
        handle=ct.c_ssize_t()
        check(d and self.display(d,0x322C,ct.byref(handle)) and handle.value==self.handle,
              "active MuJoCo EGL display differs from approved device")
        return dict(cuda=self.cuda,egl_index=self.index,uuid=self.identity[0],pci=self.identity[1],current=True)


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
