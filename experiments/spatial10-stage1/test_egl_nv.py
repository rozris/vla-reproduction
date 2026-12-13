"""No CUDA or GL context is initialized by these tests."""
import os
from pathlib import Path
import tempfile
import unittest
import uuid
from unittest.mock import Mock,patch
import numpy as np

import paths
from batch import output
from inventory import sha,read
import pi_device as hw
import import_h10 as transfer
from egl_check import GPU1,PCI1,target

DEVICE=dict(index=1,uuid=GPU1,pci=PCI1)
OBSERVED=[dict(drm=[],nv=dict(ok=0,handle=-1)),dict(drm=[],nv=dict(ok=1,handle=0)),
          dict(drm=[dict(sysfs="/sys/devices/pci0000:00/0000:00:02.0")]),dict(drm=[]),dict(drm=[])]


def driver(uid=GPU1,pci=PCI1):
    lib=Mock()
    lib.cuDeviceGet.side_effect=lambda p,i:setattr(p._obj,"value",0) or 0
    lib.cuDeviceGetUuid.side_effect=lambda p,d:setattr(p,"raw",uuid.UUID(uid[4:]).bytes) or 0
    lib.cuDeviceGetPCIBusId.side_effect=lambda p,n,d:setattr(p,"value",pci.encode()) or 0
    return lib


class EGLTests(unittest.TestCase):
    def test_extension_query(self):
        import ctypes as ct
        def call(device,attr,value):
            self.assertEqual((device,attr),(72,0x323A))
            self.assertEqual(ct.sizeof(value._obj),ct.sizeof(ct.c_void_p))
            value._obj.value=0
            return 1
        self.assertEqual(hw.query_nv(call,72,lambda:0x3000),dict(ok=1,handle=0,error="0x3000"))
        self.assertEqual(hw.query_nv(lambda *args:0,71,lambda:0x3004),dict(ok=0,handle=-1,error="0x3004"))

    def test_visible_zero_is_physical_one(self):
        lib=driver()
        self.assertEqual(hw.resolve(DEVICE,OBSERVED,lib),(1,(GPU1,PCI1)))
        self.assertEqual(lib.cuDeviceGetUuid.call_count,1)
        self.assertEqual(lib.cuDeviceGetUuid.call_args.args[1].value,0)
        self.assertEqual(hw.resolve(DEVICE,OBSERVED[::-1],lib)[0],3)

    def test_nv_preferred_over_same_gpu_aliases_in_any_order(self):
        drm=dict(drm=[dict(sysfs="/devices/"+PCI1)])
        for alias in (drm,dict(drm=[],uuid=GPU1),dict(drm,nv=dict(ok=0,handle=-1))):
            for rows,chosen in (([alias,OBSERVED[1]],1),([OBSERVED[1],alias],0)):
                with self.subTest(rows=rows),patch.object(hw,"log_egl") as log:
                    self.assertEqual(hw.resolve(DEVICE,rows,driver()),(chosen,(GPU1,PCI1)))
                    selection=log.call_args.kwargs
                    self.assertEqual(selection["method"],"nv_cuda")
                    self.assertEqual(selection["chosen"],chosen)
                    self.assertEqual(selection["candidates"][chosen]["nv_query"]["handle"],0)
                    self.assertEqual(selection["candidates"][1-chosen]["decision"],
                                     "same_gpu_alias_without_verified_cuda")

    def test_ambiguous_nv_never_falls_back_to_unique_drm(self):
        rows=[OBSERVED[1],dict(drm=[dict(sysfs="/devices/"+PCI1)]),OBSERVED[1]]
        with self.assertRaisesRegex(ValueError,"multiple verified"):
            hw.resolve(DEVICE,rows,driver())

    def test_conflicting_secondary_alias_blocks_nv(self):
        conflict=dict(uuid=hw.UUID,drm=[dict(sysfs="/devices/"+PCI1)])
        with self.assertRaisesRegex(ValueError,"conflicting EGL identity"):
            hw.resolve(DEVICE,[OBSERVED[1],conflict],driver())

    def test_no_nv_requires_unique_legacy_match(self):
        drm=dict(drm=[dict(sysfs="/devices/"+PCI1)])
        lib=driver()
        self.assertEqual(hw.resolve(DEVICE,[OBSERVED[0],drm],lib),(1,(None,PCI1)))
        with self.assertRaisesRegex(ValueError,"uniquely"):
            hw.resolve(DEVICE,[OBSERVED[0],drm,dict(drm=[],uuid=GPU1)],lib)
        lib.cuDeviceGet.assert_not_called()

    def test_wrong_device_or_conflict(self):
        for lib in (driver(hw.UUID),driver(pci="0000:98:00.0")):
            with self.assertRaises(ValueError):hw.resolve(DEVICE,OBSERVED,lib)
        for row in (dict(uuid=hw.UUID),dict(drm=[dict(sysfs="/devices/0000:98:00.0")]),
                    dict(nv=dict(ok=1,handle=1)),dict(nv=dict(ok=0,handle=0))):
            with self.assertRaises(ValueError):hw.resolve(DEVICE,[dict(OBSERVED[1],**row)],driver())
        with self.assertRaises(ValueError):hw.resolve(DEVICE,OBSERVED*2,driver())
        with self.assertRaises(ValueError):target(dict(index=0,uuid=hw.UUID,pci="0000:98:00.0"))

    def test_existing_uuid_drm(self):
        for row in (dict(drm=[],uuid=GPU1),dict(drm=[dict(sysfs="/devices/"+PCI1)])):
            lib=driver()
            self.assertEqual(hw.resolve(DEVICE,[row],lib)[0],0)
            lib.cuDeviceGet.assert_not_called()

    def test_no_probe_before_gate(self):
        import pi_batch as b
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp,patch.object(b,"RUNS",Path(tmp)),patch.object(b,"probe") as probe:
            with self.assertRaises(FileNotFoundError):
                b.run(Path(tmp),SimpleNamespace(parts="h10",device=DEVICE,seconds=500,bytes=1,reserve=0))
            probe.assert_not_called()

    def test_import(self):
        # This branch changes model and evaluation code, so the narrow EGL waiver must fail.
        import subprocess
        import paths
        with self.assertRaisesRegex(ValueError,"outside EGL"):
            transfer.compatible()
        with tempfile.TemporaryDirectory() as tmp:
            checkout=Path(tmp)/"audit"
            subprocess.run(["git","clone","--quiet","--shared","--no-checkout",paths.ROOT,checkout],check=True)
            subprocess.run(["git","-C",checkout,"checkout","--quiet","--detach",
                            "a0387f1cd660dff8851db3e9a9e01cd289d922fe"],check=True)
            with patch.object(paths,"ROOT",checkout),patch.object(paths,"HERE",checkout/"experiments/spatial10-stage1"):
                validated=transfer.compatible()
        with tempfile.TemporaryDirectory() as tmp:
            runs=Path(tmp)
            src=runs/"pi-k8-hlpe914v"
            dest=runs/"new"
            dest.mkdir()
            (dest/"gpu1-revision").write_text(transfer.code()["commit"])
            folder=src/"compatibility"
            root=src/"h10"
            ep=runs/"priority-YJaBCiNJ/pi-smoke/pi05/fifo-smoke-0-0"
            for d in (folder,root,ep/"model"):d.mkdir(parents=True)
            profile=ep.parents[1]/"approved-profile.json"
            config=ep/"configuration.json"
            arr=np.ones((10,7))
            np.savez(ep/"model/00001.npz",**{"native/actions":arr})
            np.savez(ep/"sent-00001.npz",x=np.ones(1))
            c=dict(contracts={},runtime_env={},runtime_assets=dict(autotuning={}),contract_sha256=dict(checkpoint="abc"))
            output(config,dict(**c,conditions=dict(sampling=dict(seed=17)),initial_rng="start"))
            output(profile,dict(models=dict(pi05=c)))
            spec=dict(code=transfer.REV,gpu_uuid=GPU1,allocation=DEVICE,reference_rng="start",reference_seed=17)
            for key,f in dict(profile=profile,configuration=config,wire=ep/"sent-00001.npz",reference=ep/"model/00001.npz").items():
                spec[key]=str(f)
                spec[key+"_sha256"]=sha(f)
            path=src/"compatibility.json"
            output(path,spec)
            approval=src/"compatibility-approval.json"
            output(approval,dict(stage="compatibility",scope=spec,spec=sha(path),decision="yes"))
            output(src/"allocation.json",dict(device=DEVICE,retune=False))
            gpu=dict(device=DEVICE,logical=0,jax_id=0)
            meta=dict(gpu=gpu,weights="a"*64,h=10,seed=17,noise_shape=[1,10,32],noise_sha="b"*64,
                      runtime=dict(jax_enable_compilation_cache=False,ptxas="/mock"))
            for i in (1,2):
                output(folder/f"h10-{i}.json",meta)
                np.save(folder/f"h10-{i}.npy",arr)
            output(folder/"comparison.json",dict(bitwise=True,max_abs=0.,allocation=DEVICE,reference=spec["reference_sha256"]))
            output(folder/"result.json",dict(spec=sha(path),repeatable=True,reference_equal=True))
            (folder/"process.log").touch()
            proof=src/"compatibility-proof.json"
            output(proof,{str(f):sha(f) for f in (path,approval,*folder.iterdir())})
            output(root/"profile.json",dict(code_commit=transfer.REV,models=dict(pi05=dict(**c,alignment_k8=True,
                   generation_horizon=10,allocation=DEVICE,gpu_proof=gpu))))
            plan=root/"plan.json"
            output(plan,dict(code=dict(commit=transfer.REV),part="h10",gpu=GPU1,allocation=DEVICE,compatibility=sha(proof),
                   profile_sha=sha(root/"profile.json"),source_profile=sha(profile),states={},cells=["fixture"]))
            pin=sha(plan)
            output(root/"approval.json",dict(plan=pin,decision="yes"))
            with patch.object(transfer,"compatible",return_value=validated),patch.object(transfer,"PIN",pin),patch.object(transfer,"gate",return_value="render"),patch(
                "priority_plan.validate_pi"),patch("smoke.inspect"),patch("local_runtime.pi_v4_paths",return_value="/mock"),patch(
                "verify.request",return_value=({"before":"start"},None)),patch("pi_batch.selected",return_value=["fixture"]):
                transfer.main(dest)
                self.assertEqual(sha(plan),pin)
                self.assertFalse((dest/"h10/approval.json").exists())
                self.assertEqual(read(dest/"compatibility-import.json")["source_plan"],pin)
                np.save(folder/"h10-2.npy",arr+1)
                with self.assertRaises(ValueError):transfer.main(dest)
                with self.assertRaises(ValueError):transfer.replay(folder,spec,c)
