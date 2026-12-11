import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from priority_plan import migrated_env, pi_profile, file_record, validate_pi, PI
import local_runtime as local
from batch import output
from inventory import sha,read
from oft_preflight import UUID
from design import sampling


class PiV4(unittest.TestCase):
    def test_profile_launch_and_evidence(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            files=dict(ptxas="cuda/bin/ptxas",libdevice="cuda/nvvm/libdevice/libdevice.10.bc",
                       tokenizer="data/big_vision/paligemma_tokenizer.model",autotuning="fixed.pbtxt")
            assets={}
            for role,name in files.items():
                p=root/name;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(role.encode())
                assets[role]=file_record(p)
            (root/files["ptxas"]).chmod(0o700)
            (root/"uv.lock").touch()
            flags=f'--xla_gpu_cuda_data_dir={root}/cuda --xla_gpu_load_autotune_results_from={root}/fixed.pbtxt --xla_gpu_require_complete_aot_autotune_results'
            env=dict(XLA_FLAGS=flags,CUDA_ROOT=str(root/"cuda"),OPENPI_DATA_HOME=str(root/"data"),
                     JAX_ENABLE_COMPILATION_CACHE="false")
            sp=root/"sampling";norm=root/"norm"
            output(sp,dict(assets=assets,environment=dict(XLA_FLAGS=flags)))
            output(norm,{})
            original=sha(sp)
            coordinates=dict(model=PI,H=10,K=10,task=6,trial=0)
            group=sampling(coordinates,"initial","checkpoint",original)
            c=dict(model=PI,upstream=str(root),upstream_sha="215abfb217dbac7d5f1273282331b9b1866c0479",
                   contracts=dict(sampling=str(sp),normalization=str(norm)),contract_sha256=dict(sampling=original))
            src=root/"v4";dst=root/"new";settings=root/"logged-env"
            output(src,dict(models={PI:c},gpu0_uuid=UUID));output(settings,env)
            with patch("priority_plan.TUNE",assets["autotuning"]["sha256"]):
                with self.assertRaises(ValueError):pi_profile(src,dst,{},None)
                pi_profile(src,dst,{},settings)
                new=read(dst)["models"][PI]
                self.assertEqual(group,sampling(coordinates,"initial","checkpoint",sha(sp)))
                self.assertEqual(c["contract_sha256"],new["contract_sha256"])
                parent={"PATH":"/usr/bin"}
                child=local.model_environment(new,parent)
                self.assertEqual(parent,{"PATH":"/usr/bin"})
                self.assertEqual(local.model_environment({"model":"gr00t_n16"},parent),parent)
                with patch.dict(os.environ,child,clear=True):
                    self.assertEqual(local.pi_v4_audit(new,False)["ptxas"],str(root/files["ptxas"]))
                    with self.assertRaises(ValueError):local.pi_v4_audit(new,True)
                    with patch.dict(os.environ,PATH="/usr/bin"):
                        with self.assertRaises(ValueError):local.pi_v4_audit(new,False)
                for change in (dict(JAX_ENABLE_COMPILATION_CACHE="true"),dict(XLA_FLAGS=flags+" --xla_gpu_require_complete_aot_autotune_results=false"),
                               dict(PATH="/unapproved"),dict(OPENPI_DATA_HOME=str(root))):
                    with self.assertRaises((ValueError,OSError)):validate_pi(dict(new,runtime_env=dict(env,**change)))

    def test_migration_rejects_conflicts(self):
        with self.assertRaisesRegex(ValueError,"conflicting"):
            migrated_env({},{"runtime_env":{"JAX_ENABLE_COMPILATION_CACHE":False}},{"JAX_ENABLE_COMPILATION_CACHE":"true"})
