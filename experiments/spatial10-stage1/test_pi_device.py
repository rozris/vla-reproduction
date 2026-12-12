import ctypes as ct
import fcntl
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import uuid

import paths
import pi_device as hw
from batch import output
from inventory import sha
import smoke

UID="GPU-01234567-abcd-4567-abcd-111111111111"
D=dict(index=1,uuid=UID,pci="0000:ab:00.0",name="NVIDIA H100 NVL",compute="9.0",driver="560.35.03")


class Isolation(unittest.TestCase):
    def test_physical(self):
        with patch("subprocess.check_output",return_value=f"1, {UID}, 00000000:AB:00.0, NVIDIA H100 NVL, 9.0, 560.35.03") as call:
            self.assertEqual(hw.discover(1,UID),D)
            self.assertEqual(call.call_args.args[0][1:3],["-i","1"])
            for n,u in ((0,UID),(1,hw.UUID),(1,"bad"),(2,UID)):
                with self.assertRaises(ValueError):hw.discover(n,u)

    def test_competition(self):
        def query(cmd,**kw):
            index=cmd[2]
            if cmd[3]=="--query-gpu=uuid":return [hw.UUID,UID][int(index)]
            return "500" if index=="0" else ""
        with patch("subprocess.check_output",side_effect=query) as smi,patch("os.getpgid",return_value=600),patch("os.killpg") as kill:
            smoke.gpu(UID,index=1)
            self.assertTrue(all(x.args[0][2]=="1" for x in smi.call_args_list))
            with self.assertRaises(ValueError):smoke.gpu(hw.UUID)
            with patch("smoke.query",side_effect=[UID,"500"]):
                with self.assertRaises(ValueError):smoke.gpu(UID,100,index=1)
            with patch("smoke.query",side_effect=[UID,"500"]):smoke.gpu(UID,600,index=1)
            kill.assert_not_called()

    def test_oft_lock(self):
        with TemporaryDirectory() as d:
            runs=Path(d)
            root=runs/hw.OFT_RUN/"study"
            root.mkdir(parents=True)
            output(root/"plan.json",dict(gpu=hw.UUID,scope=["openvla_oft"]))
            pin=sha(root/"plan.json")
            output(root/"approval.json",dict(schema="priority-approval-v1",plan_sha256=pin,subject="mock"))
            with (root/"runner.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                with self.assertRaises(ValueError):hw.oft_active(runs,D)
                with patch.object(hw,"OFT_PLAN",pin):
                    self.assertEqual(hw.oft_active(runs,D),[pin])
                    with self.assertRaises(ValueError):hw.oft_active(runs,dict(index=0,uuid=hw.UUID))
                    with self.assertRaises(ValueError):hw.oft_active(runs)
                    self.assertEqual(sha(root/"plan.json"),pin)
                    (root/"approval.json").write_text('{"schema":"wrong"}')
                    with self.assertRaises(ValueError):hw.oft_active(runs,D)
            self.assertEqual(hw.oft_active(runs),[])

    def test_cuda_is_logical_zero(self):
        lib=Mock()
        def put(p,n):
            p._obj.value=n
            return 0
        lib.cuInit.return_value=0
        lib.cuDeviceGetCount.side_effect=lambda p:put(p,1)
        lib.cuDeviceGet.side_effect=lambda p,n:put(p,n)
        lib.cuDriverGetVersion.side_effect=lambda p:put(p,12060)
        lib.cuDeviceGetPCIBusId.side_effect=lambda buf,*a:setattr(buf,"value",b"0000:AB:00.0") or 0
        lib.cuDeviceGetUuid.side_effect=lambda buf,*a:setattr(buf,"raw",uuid.UUID(UID[4:]).bytes) or 0
        gpu=SimpleNamespace(device_kind=D["name"],id=0,client=SimpleNamespace(platform_version="CUDA"))
        jax=SimpleNamespace(devices=lambda k:[gpu],__version__="fixture")
        with TemporaryDirectory() as d,patch.dict(os.environ,hw.environment(D,Path(d))),patch("ctypes.CDLL",return_value=lib),patch("importlib.metadata.version",return_value="fixture"):
            model=hw.jax_proof(D,jax)
            self.assertEqual(model["jax_id"],0)
            with self.assertRaises(ValueError):hw.cuda(dict(D,pci="0000:00:00.0"))
            gpu.id=1
            with self.assertRaises(ValueError):hw.jax_proof(D,jax)
            lib.cuDeviceGetCount.side_effect=lambda p:put(p,2)
            with self.assertRaises(ValueError):hw.cuda(D)

    def test_egl_not_cuda_ordinal(self):
        self.assertEqual(hw.select(D,[(hw.UUID,None),(None,None),(None,D["pci"])]),2)
        for ids in ([(None,None)],[(UID,None),(None,D["pci"])],[(hw.UUID,D["pci"])]):
            with self.assertRaises(ValueError):hw.select(D,ids)
        display=hw.Display.__new__(hw.Display)
        display.index=2
        display.identity=(UID,None)
        display.handle=101
        with patch.dict(os.environ,{}):
            display.bind([ct.c_void_p(99),ct.c_void_p(101)])
            self.assertEqual(os.environ["MUJOCO_EGL_DEVICE_ID"],"1")
            with self.assertRaises(ValueError):display.bind([ct.c_void_p(99)])
        display.lib=Mock()
        display.lib.eglGetError.return_value=0x3000
        display.cuda=dict(device=D,logical=0,driver_api=12060)
        display.display=lambda d,a,out:setattr(out._obj,"value",101) or 1
        renderer=display.current(Mock())
        model=dict(display.cuda,jax_id=0,jax="fixture",platform_version="CUDA")
        hw.audit(D,renderer,model)
        with self.assertRaises(ValueError):hw.audit(D,dict(renderer,uuid=hw.UUID),model)
        display.handle=102
        with self.assertRaises(ValueError):display.current(Mock())

    def test_archived_h10_and_tuning(self):
        import json
        import numpy as np
        import pi_horizon_probe as probe
        def simulate(cmd,env,uid,out,*args,device):
            self.assertEqual(uid,UID)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"],UID)
            self.assertEqual(device,D)
            h,attempt=cmd[-3],cmd[-1]
            if attempt=="0":
                self.assertNotIn("load_autotune",env["XLA_FLAGS"])
                (out/f"h{h}.pbtxt").write_text("new")
            else:
                self.assertIn("require_complete_aot",env["XLA_FLAGS"])
                np.save(out/f"h{h}-{attempt}.npy",np.ones((int(h),7)))
                output(out/f"h{h}-{attempt}.json",dict(weights="mock"))
        with TemporaryDirectory() as folder,patch.object(hw,"discover",return_value=D),patch.object(
                probe,"validate_pi"),patch("smoke.inspect"),patch("smoke.supervise",side_effect=simulate):
            root=Path(folder)
            source=root/"old.pbtxt"
            source.write_text("old")
            flags=f"--xla_gpu_load_autotune_results_from={source} --xla_gpu_require_complete_aot_autotune_results"
            output(root/"profile",dict(models=dict(pi05=dict(python="mock",upstream="mock",
                runtime_env=dict(XLA_FLAGS=flags),runtime_assets=dict(autotuning=dict(path=str(source)))))))
            for name in ("configuration","wire"):output(root/name,{})
            spec=dict(allocation=D,gpu_uuid=UID,seconds=1000,reserve_bytes=0,budget_bytes=10000)
            for name,h,tune,mismatch in (("compatibility",10,False,False),("bad",10,False,True),
                    ("retune",10,True,False),("tuning",12,True,False),("probe",12,False,False)):
                conf=dict(spec)
                keys=["profile","configuration","wire"]
                if h==10:
                    conf["reference_seed"]=7
                    np.savez(root/"reference.npz",**{"native/actions":np.ones((10,7))+mismatch})
                    conf["reference"]=str(root/"reference.npz")
                    conf["reference_sha256"]=sha(conf["reference"])
                elif not tune:
                    conf["h12_autotune"]=str(root/"tuning/h12.pbtxt")
                    conf["h12_autotune_sha256"]=sha(conf["h12_autotune"])
                for key in keys:
                    conf[key]=str(root/key)
                    conf[key+"_sha256"]=sha(root/key)
                path=root/(name+".json")
                output(path,conf)
                with patch("sys.argv",["probe",str(path),str(root/name),"--approved-sha",sha(path),*(["--tune"] if tune else [])]):
                    if mismatch:
                        with self.assertRaisesRegex(ValueError,"fixed observation mismatch"):probe.main()
                    else:probe.main()
                self.assertEqual(source.read_text(),"old")
            self.assertTrue(json.loads((root/"compatibility/result.json").read_text())["reference_equal"])
