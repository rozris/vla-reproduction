import errno
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import slim
import slim_assets as sa


class SlimAssets(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.full = self.root / "full"
        self.wt = self.root / "slim"
        self.base = self.root / "base"
        for p in (self.full, self.wt, self.base):
            p.mkdir()
        self.lib = self.full / "LIBERO"
        bench = self.lib / "libero/libero"
        for name in ("assets","bddl_files","init_files"):
            p = bench / name
            p.mkdir(parents=True)
            (p/"immutable").write_bytes(name.encode())
        (bench/"__init__.py").write_text("# fixture; do not import for verification\n")
        source = self.commit(self.full)
        tree = sa.git(self.full, "rev-parse", source+":LIBERO")
        rows = [[p.relative_to(self.full).as_posix(), p.stat().st_size, sa.sha(p)]
                for p in sorted(self.lib.rglob("*")) if p.is_file()]
        raw = json.dumps(rows, ensure_ascii=True, separators=(",",":")).encode("ascii")
        self.out = self.base / "h100-state/immutable/libero" / tree / "LIBERO"
        (self.wt/"repro").mkdir()
        (self.wt/"repro/libero.files.json").write_bytes(raw)
        (self.wt/"repro/assets.lock.json").write_bytes(sa.data(dict(schema="vla_slim_assets_v1",
            source_revision=source, libero=dict(path="LIBERO", git_tree=tree, files=len(rows),
            bytes=sum(r[1] for r in rows),manifest_sha256=hashlib.sha256(raw).hexdigest()))))
        (self.wt/".gitignore").write_text("/LIBERO\n/.slim-runtime/\n")
        self.commit(self.wt)
        self.config = self.wt/".slim-runtime/libero-config/config.yaml"

    @staticmethod
    def commit(repo):
        sa.git(repo,"init","-q")
        sa.git(repo,"add",".")
        sa.git(repo,"-c","user.name=CPU Fixture","-c","user.email=fixture@example.invalid",
               "-c","commit.gpgsign=false","commit","-qm","fixture")
        return sa.code_sha(repo)

    def deploy(self):
        self.addCleanup(self.thaw_fixture)
        return sa.bind(self.wt, self.base, self.full)

    def thaw_fixture(self):
        # Tests own this synthetic fixture; never chmod a production snapshot.
        if self.out.is_dir():
            for d,_,_ in os.walk(self.out.parent):
                os.chmod(d,0o700)

    def test_materialize_once_ignores_runtime_and_preserves_source(self):
        content = [(p,p.stat().st_mode,sa.sha(p)) for p in self.lib.rglob("*") if p.is_file()]
        a = self.deploy()
        prev = self.out.stat().st_ino, self.config.stat().st_ino
        self.assertEqual(sa.bind(self.wt, self.base), a)
        self.assertEqual((self.out.stat().st_ino,self.config.stat().st_ino), prev)
        self.assertEqual(sa.git(self.wt,"status","--porcelain"), "")
        sa.git(self.wt,"check-ignore","LIBERO",".slim-runtime/libero-config/config.yaml")
        self.assertTrue(all(not x.stat().st_mode & 0o222 for x in self.out.rglob("*")))
        self.assertFalse(list(self.out.rglob("__pycache__")))
        self.assertTrue(all(p.stat().st_mode==m and sa.sha(p)==h for p,m,h in content))
        (self.wt/"other").write_text("dirty")
        self.assertIn("other", sa.git(self.wt,"status","--porcelain"))

    def test_missing_bind_never_materializes(self):
        with self.assertRaisesRegex(sa.ContractError,"explicit"):
            sa.bind(self.wt,self.base)
        self.assertFalse(self.out.exists())

    def test_missing_config_never_uses_old(self):
        self.deploy()
        good = self.config.read_bytes()
        old = self.base/"h100-state/libero-config/config.yaml"
        old.parent.mkdir()
        old.write_bytes(good)
        self.config.unlink()
        with patch.dict(os.environ,LIBERO_CONFIG_PATH=str(old.parent)):
            with self.assertRaises(FileNotFoundError):
                sa.binding(self.wt,self.base,source=True)
        self.assertEqual(old.read_bytes(), good)

    def test_changed_config_rejected_without_rebinding(self):
        self.deploy()
        bad = b'{"benchmark_root": "/another/benchmark"}\n'
        self.config.write_bytes(bad)
        with self.assertRaisesRegex(sa.ContractError,"local LIBERO config mismatch"):
            sa.binding(self.wt,self.base)
        with self.assertRaisesRegex(sa.ContractError,"existing runtime differs"):
            sa.bind(self.wt,self.base)
        self.assertEqual(self.config.read_bytes(),bad)

    def test_wrong_link_rejected_before_any_replacement(self):
        (self.wt/"LIBERO").symlink_to(self.lib)
        with self.assertRaisesRegex(sa.ContractError,"disagrees"):
            self.deploy()
        self.assertEqual((self.wt/"LIBERO").resolve(),self.lib)
        self.assertFalse(self.out.exists())

    def test_writable_existing_asset_never_chmodded(self):
        self.deploy()
        self.out.parent.chmod(0o755)
        with self.assertRaisesRegex(sa.ContractError,"writable fixed asset"):
            sa.bind(self.wt,self.base)
        self.assertEqual(self.out.parent.stat().st_mode & 0o777,0o755)

    def test_extra_bytecode_stops(self):
        self.deploy()
        self.out.chmod(0o755)
        (self.out/"extra.pyc").write_bytes(b"bad")
        self.out.chmod(0o555)
        with self.assertRaisesRegex(sa.ContractError,"extra.pyc"):
            sa.binding(self.wt,self.base)

    def test_tampered_same_length_blob_stops(self):
        self.deploy()
        target=self.out/"libero/libero/assets/immutable"
        target.chmod(0o644)
        target.write_bytes(b"xxxxxx")
        target.chmod(0o444)
        with self.assertRaisesRegex(sa.ContractError,"content mismatch"):
            sa.binding(self.wt,self.base)

    def test_manifest_tamper_stops(self):
        ls = self.wt/"repro/libero.files.json"
        ls.write_bytes(ls.read_bytes()+b"\n")
        with self.assertRaisesRegex(sa.ContractError,"SHA-256 mismatch"):
            sa.contract(self.wt)

    def test_existing_empty_publish_target_is_not_replaced(self):
        src = self.root/"staging"
        dst = self.root/"target"
        src.mkdir()
        dst.mkdir()
        inode = dst.stat().st_ino
        with self.assertRaises(FileExistsError):
            sa.noreplace(src,dst)
        self.assertTrue(src.is_dir())
        self.assertEqual(dst.stat().st_ino,inode)

    def test_hardlinked_and_symlink_files_rejected(self):
        self.deploy()
        target = self.out/"libero/libero/assets/immutable"
        other = self.root/"hardlinked"
        os.link(target, other)
        with self.assertRaisesRegex(sa.ContractError,"LIBERO file"):
            sa.binding(self.wt,self.base)
        other.unlink()
        target.parent.chmod(0o755)
        target.unlink()
        target.symlink_to(self.lib/"libero/libero/assets/immutable")
        target.parent.chmod(0o555)
        with self.assertRaisesRegex(sa.ContractError,"LIBERO file"):
            sa.binding(self.wt,self.base)

    def test_filesystem_without_noreplace_still_never_replaces(self):
        with patch.object(sa,"noreplace",side_effect=OSError(errno.EOPNOTSUPP,"fixture")):
            self.deploy()
            self.assertNotEqual(self.out.stat().st_mode & 0o555,0)
            self.assertFalse(self.out.parent.stat().st_mode & 0o222)
            extra = self.root/"new-stage"
            (extra/"LIBERO").mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                sa.publish_stage(extra,self.out.parent)
            self.assertTrue((extra/"LIBERO").is_dir())

    def test_extractor_rejects_nonregular_or_unlisted_members(self):
        spec, files = sa.contract(self.wt)
        for name, mode in (("LIBERO/libero/libero/__init__.py",tarfile.SYMTYPE),
                           ("LIBERO/libero/libero/__init__.py",tarfile.LNKTYPE),
                           ("LIBERO/unlisted",tarfile.REGTYPE)):
            with self.subTest(kind=mode):
                buf = io.BytesIO()
                with tarfile.open(fileobj=buf,mode="w") as f:
                    d = tarfile.TarInfo("LIBERO")
                    d.type = tarfile.DIRTYPE
                    f.addfile(d)
                    ent = tarfile.TarInfo(name)
                    ent.type = mode
                    f.addfile(ent)
                buf.seek(0)
                class Stream:
                    stdout = buf
                    def wait(self): return 0
                    def poll(self): return 0
                stage = Path(tempfile.mkdtemp(dir=self.root))
                with patch.object(sa,"git",return_value=spec["libero"]["git_tree"]), \
                     patch.object(sa.subprocess,"Popen",return_value=Stream()):
                    with self.assertRaisesRegex(sa.ContractError,"invalid archive member"):
                        sa.extract(self.full,spec["source_revision"],spec["libero"]["git_tree"],stage,files)


class SlimPolicy(unittest.TestCase):
    def test_defaults_valid_and_jst(self):
        result = slim.valid_policy(SimpleNamespace(deadline=None,bytes=1,total_bytes=2,reserve=3))
        self.assertTrue(result.endswith("+09:00"))

    def test_expired_bare_bad_or_inverted_cap_are_rejected(self):
        for end in ("yes","2035-01-01T00:00:00","2000-01-01T00:00:00+09:00"):
            with self.subTest(end=end):
                with self.assertRaises((sa.ContractError,ValueError)):
                    slim.valid_policy(SimpleNamespace(deadline=end,bytes=1,total_bytes=2,reserve=3))
        with self.assertRaises(sa.ContractError):
            slim.valid_policy(SimpleNamespace(deadline=None,bytes=3,total_bytes=2,reserve=0))


if __name__=="__main__":
    unittest.main()
