import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch
from local_runtime import BASE, REGISTRATION, TRAINING, assets, environment, resolver
from inventory import sha


class Runtime(unittest.TestCase):
    def test_registration_alias_scope(self):
        db=ModuleType("cosmos_policy.db")
        alias=ModuleType("cosmos_policy.alias")
        late=ModuleType(REGISTRATION)
        def original(uri):return uri
        db.get_checkpoint_path=alias.lookup=original
        with patch.dict(sys.modules,{db.__name__:db,alias.__name__:alias,REGISTRATION:late}):
            with self.assertRaisesRegex(RuntimeError,"injected"):
                with resolver(db,"/approved/vae.pth"):
                    late.lookup=db.get_checkpoint_path
                    for uri in TRAINING:
                        exec("value=lookup(uri)",dict(late.__dict__,uri=uri))
                        with self.assertRaisesRegex(ValueError,"during inference"):late.lookup(uri)
                    self.assertEqual(alias.lookup(BASE+"tokenizer/tokenizer.pth"),"/approved/vae.pth")
                    with self.assertRaises(ValueError):late.lookup("hf://other")
                    raise RuntimeError("injected")
            for fn in (db.get_checkpoint_path,alias.lookup,late.lookup):self.assertIs(fn,original)

    def test_nested_corruption_and_environment(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"token";p.write_bytes(b"abc")
            nested={"tokenizer":{"model":{"path":str(p),"bytes":3,"sha256":sha(p)}}}
            assets(nested)
            p.write_bytes(b"def")
            with self.assertRaises(ValueError):assets(nested)
        with self.assertRaises(ValueError):environment(dict(model="cosmos_policy",runtime_env={"COSMOS_SMOKE":"1"}))
        with self.assertRaises(ValueError):environment(dict(model="pi05",runtime_env={"CUDA_VISIBLE_DEVICES":"1"}))

    def test_t5_work_copy_and_postcheck(self):
        import json
        import os
        import local_runtime as local
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            weights=root/"weights"
            weights.mkdir()
            source=weights/"libero_t5_embeddings.pkl"
            source.write_bytes(b"verified test embedding")
            manifest=root/"manifest.json"
            manifest.write_text(json.dumps({"files":{source.name:{"sha256":sha(source)}}}))
            cfg=dict(checkpoint_dir=str(weights),contracts=dict(checkpoint=str(manifest)),
                     runtime_assets={"vae":{"path":str(root/"vae")}})
            db=ModuleType("cosmos_policy.db")
            db.get_checkpoint_path=lambda path:path
            with (patch.object(local,"validate"),patch.dict(os.environ,local.ENV),
                  patch.dict(sys.modules,{db.__name__:db}),
                  patch.object(local.importlib,"import_module",return_value=db)):
                with self.assertRaisesRegex(ValueError,"T5 embeddings changed"):
                    with local.cosmos_assets(cfg,root) as copied:
                        self.assertEqual(db.get_checkpoint_path(BASE+"tokenizer/tokenizer.pth"),str(root/"vae"))
                        self.assertEqual(sha(copied),sha(source))
                        copied.write_bytes(b"changed")
                self.assertEqual(source.read_bytes(),b"verified test embedding")
                self.assertTrue((copied.parent/"asset-check.json").exists())
