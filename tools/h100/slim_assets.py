"""Pinned external assets for the slim branch. Stdlib only, Linux/H100."""
import ctypes
from contextlib import contextmanager
import errno
import fcntl
import hashlib
from importlib.machinery import PathFinder
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "repro/assets.lock.json"
HEX64 = re.compile("[0-9a-f]{64}")
HEX40 = re.compile("[0-9a-f]{40}")


class ContractError(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise ContractError(message)


def read(p):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON key")
        return obj
    return json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=unique)


def data(obj):
    return (json.dumps(obj, sort_keys=True, indent=2) + "\n").encode("utf-8")


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(wt, *args):
    return subprocess.check_output(["git", "-C", str(wt), *args],
                                   env=dict(os.environ, GIT_OPTIONAL_LOCKS="0")).decode().strip()


def code_sha(wt=ROOT):
    return git(wt, "rev-parse", "HEAD")


def home_base():
    return Path.home().resolve() / "vla-reproduction"


def contract(wt=ROOT):
    lock = wt / "repro/assets.lock.json"
    table = wt / "repro/libero.files.json"
    obj = read(lock)
    require(obj["schema"] == "vla_slim_assets_v1" and HEX40.fullmatch(obj["source_revision"]),
            "bad asset lock")
    spec = obj["libero"]
    require(spec["path"] == "LIBERO" and HEX40.fullmatch(spec["git_tree"]), "bad LIBERO lock")
    require(sha(table) == spec["manifest_sha256"], "LIBERO file manifest SHA-256 mismatch")
    rows = read(table)
    require(rows == sorted(rows) and len(rows) == spec["files"], "LIBERO file manifest count/order")
    files = {}
    for path, size, pin in rows:
        p = PurePosixPath(path)
        require(p.as_posix() == path and p.parts[0] == "LIBERO" and len(p.parts) >= 2
                and ".." not in p.parts and not p.is_absolute() and "\\" not in path
                and not any(ord(c) < 32 for c in path)
                and path not in files and type(size) is int and size >= 0
                and HEX64.fullmatch(pin), "bad LIBERO file manifest row")
        files[path] = (size, pin)
    require(sum(size for size, _ in files.values()) == spec["bytes"], "LIBERO byte count")
    return obj, files


def canonical(p, *, exists=True):
    p = Path(p)
    require(p.is_absolute() and p == p.resolve(strict=exists),
            f"refuse non-canonical path or symlink: {p}")
    return p


def private_dir(p):
    canonical(p, exists=False)
    p.mkdir(parents=True, exist_ok=True, mode=0o700)
    canonical(p)
    require(p.is_dir(), f"not directory: {p}")
    return p


def regular(p):
    require(not p.is_symlink() and p.is_file() and p.stat().st_nlink == 1,
            f"expected ordinary private file: {p}")
    return p


@contextmanager
def lock_dir(p):
    # Never follow a pre-positioned symlink for the lock.
    fd = os.open(p / ".lock", os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_RDWR, 0o600)
    try:
        st = os.fstat(fd)
        require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_uid == os.getuid(),
                "invalid lock file")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def verify_tree(path, files, *, readonly=True):
    path = canonical(path)
    require(path.is_dir() and path.name == "LIBERO", "expected LIBERO directory")
    wanted_dirs = {PurePosixPath(key).parents[i].as_posix() for key in files
                   for i in range(len(PurePosixPath(key).parents)-1)}
    actual = set()
    dirs = set()
    def walk_error(e):
        raise e
    for root, folders, names in os.walk(path, followlinks=False, onerror=walk_error):
        root = Path(root)
        rel = root.relative_to(path.parent).as_posix()
        dirs.add(rel)
        require(rel in wanted_dirs and (not readonly or not root.lstat().st_mode & 0o222),
                f"unexpected/writable directory: {rel}")
        for name in folders:
            q = root / name
            require(stat.S_ISDIR(q.lstat().st_mode), f"unexpected directory link: {q}")
        for name in names:
            p = root / name
            relname = p.relative_to(path.parent).as_posix()
            st = p.lstat()
            require(relname in files and stat.S_ISREG(st.st_mode) and st.st_nlink == 1
                    and not st.st_mode & 0o7111 and (not readonly or not st.st_mode & 0o222),
                    f"unexpected/writable/executable LIBERO file: {relname}")
            size, pin = files[relname]
            require(st.st_size == size and sha(p) == pin, f"LIBERO content mismatch: {relname}")
            actual.add(relname)
    require(actual == files.keys() and dirs == wanted_dirs, "LIBERO files/directories missing")


def extract(source, base, tree, stage, files):
    """Read only the pinned Git object; reject unexpected entries before writing them."""
    require(git(source, "rev-parse", f"{base}:LIBERO") == tree, "Git source tree mismatch")
    proc = subprocess.Popen(["git", "-C", str(source), "archive", "--format=tar", base, "--", "LIBERO"],
                            stdout=subprocess.PIPE)
    try:
        seen = set()
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            for item in tar:
                p = PurePosixPath(item.name)
                require(p.as_posix() == item.name and p.parts[0] == "LIBERO" and
                        not p.is_absolute() and ".." not in p.parts and item.name not in seen,
                        f"invalid or duplicate archive path: {item.name}")
                seen.add(item.name)
                dest = stage.joinpath(*p.parts)
                if item.isdir():
                    require(any(key.startswith(item.name + "/") for key in files), "extra archive directory")
                    dest.mkdir(mode=0o700)
                else:
                    require(item.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and
                            item.name in files and files[item.name][0] == item.size and
                            not item.mode & 0o7111, f"invalid archive member: {item.name}")
                    h = hashlib.sha256()
                    with tar.extractfile(item) as f, dest.open("xb") as out:
                        for block in iter(lambda: f.read(1 << 20), b""):
                            out.write(block)
                            h.update(block)
                    require(h.hexdigest() == files[item.name][1], "Git blob digest mismatch")
        require(proc.wait() == 0 and files.keys() <= seen, "incomplete Git archive")
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.stdout.close()
        proc.wait()


def chmod_nofollow(p, mode, *, directory=False):
    fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | (os.O_DIRECTORY if directory else 0))
    try:
        st = os.fstat(fd)
        require(stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode) and st.st_nlink == 1,
                "invalid staged permission target")
        os.fchmod(fd, mode)
    finally:
        os.close(fd)


def freeze_stage(stage):
    """Only the just-extracted canonical stage, never a reusable asset."""
    canonical(stage)
    for root, dirs, names in os.walk(stage, topdown=False, followlinks=False):
        p = Path(root)
        for name in dirs:
            require(stat.S_ISDIR((p / name).lstat().st_mode), "refuse staged directory link")
        for name in names:
            f = regular(p / name)
            chmod_nofollow(f, 0o444)
        chmod_nofollow(p, 0o555, directory=True)


def noreplace(src, dst):
    # Linux atomic directory publication, not rename() which can replace an empty directory.
    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "renameat2"):
        raise OSError(errno.ENOSYS, "renameat2 unavailable")
    call = libc.renameat2
    call.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    call.restype = ctypes.c_int
    if call(-100, os.fsencode(src), -100, os.fsencode(dst), 1):
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(dst))


def publish_stage(stage, dest):
    try:
        noreplace(stage,dest)
    except OSError as exc:
        if exc.errno not in (errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL):
            raise
        # Some remote filesystems lack RENAME_NOREPLACE. Reserve a fresh
        # directory exclusively; while writable, binding refuses to use it.
        # The parent lock protects cooperating writers. Never replace a name.
        dest.mkdir(mode=0o700)
        try:
            require(not (dest/"LIBERO").exists(), "reserved location no longer empty")
            # Linux requires write permission while changing a directory's
            # parent. Only these freshly staged directories are touched; the
            # final container stays unready until permissions are frozen again.
            chmod_nofollow(stage, 0o700, directory=True)
            chmod_nofollow(stage/"LIBERO", 0o700, directory=True)
            os.rename(stage/"LIBERO", dest/"LIBERO")
            chmod_nofollow(dest/"LIBERO", 0o555, directory=True)
            chmod_nofollow(dest, 0o555, directory=True)
        except BaseException:
            # Preserve an interrupted publication for inspection; it is unready.
            if not any(dest.iterdir()):
                dest.rmdir()
            raise


def deploy(parent, source, spec, files):
    stage = Path(tempfile.mkdtemp(prefix=".staging-", dir=parent))
    try:
        extract(source, spec["source_revision"], spec["libero"]["git_tree"], stage, files)
        verify_tree(stage / "LIBERO", files, readonly=False)
        freeze_stage(stage)
        verify_tree(stage / "LIBERO", files)
        publish_stage(stage, parent / spec["libero"]["git_tree"])
    finally:
        if stage.exists():
            # Cleanup is restricted to this call's private staging directory. Never follow links.
            for root, dirs, _ in os.walk(stage, followlinks=False):
                for name in dirs:
                    q = Path(root) / name
                    if not q.is_symlink():
                        chmod_nofollow(q, 0o700, directory=True)
                chmod_nofollow(root, 0o700, directory=True)
            shutil.rmtree(stage)


def config_bytes(asset):
    bench = asset / "libero/libero"
    paths = dict(benchmark_root=bench, bddl_files=bench / "bddl_files",
                 init_states=bench / "init_files", assets=bench / "assets")
    require(all(canonical(p).is_dir() for p in paths.values()), "invalid pinned benchmark paths")
    # JSON is valid YAML for the existing LIBERO consumer; exact bytes are compared.
    return data({k: str(v) for k, v in paths.items()})


def common(wt, base):
    wt = canonical(wt)
    base = canonical(base)
    spec, files = contract(wt)
    asset = base / "h100-state/immutable/libero" / spec["libero"]["git_tree"] / "LIBERO"
    canonical(asset, exists=False)
    require(not asset.is_relative_to(wt), "assets must be outside checkout")
    return spec, files, asset, wt / ".slim-runtime"


def receipt(wt, asset):
    return dict(schema="vla_slim_binding_v1", revision=code_sha(wt),
                lock_sha256=sha(wt / "repro/assets.lock.json"),
                asset_root=str(asset), config_sha256=hashlib.sha256(config_bytes(asset)).hexdigest())


def binding(wt=ROOT, base=None, *, full=True, source=False):
    base = home_base() if base is None else base
    spec, files, asset, runtime = common(wt, base)
    canonical(runtime)
    config = canonical(runtime / "libero-config/config.yaml")
    link = wt / "LIBERO"
    require(link.is_symlink() and os.readlink(link) == str(asset) and link.resolve(strict=True) == asset,
            "incorrect checkout LIBERO link")
    require(not asset.parent.stat().st_mode & 0o222, "writable fixed asset directory")
    if full:
        verify_tree(asset, files)
    expected = receipt(wt, asset)
    require(regular(config).read_bytes() == config_bytes(asset), "local LIBERO config mismatch")
    require(read(regular(canonical(runtime / "binding.json"))) == expected, "stale or invalid binding")
    if source:
        require(os.environ.get("LIBERO_CONFIG_PATH") == str(config.parent), "wrong LIBERO_CONFIG_PATH")
        require(sys.dont_write_bytecode, "require PYTHONDONTWRITEBYTECODE=1")
        pkg = PathFinder.find_spec("libero", sys.path)
        mod = PathFinder.find_spec("libero.libero", pkg.submodule_search_locations) if pkg and pkg.submodule_search_locations else None
        actual = Path(mod.origin).resolve() if mod and mod.origin else None
        require(actual == asset / "libero/libero/__init__.py", "LIBERO import would resolve from a different tree")
    return expected


def write_new(path, payload):
    # Expose a complete file without replacing any existing path.
    with tempfile.NamedTemporaryFile(prefix=".new-", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp, path, follow_symlinks=False)
        finally:
            tmp.unlink()


def match_or_write(p, payload):
    if p.exists() or p.is_symlink():
        require(regular(p).read_bytes() == payload, f"existing runtime differs: {p}")
    else:
        write_new(p, payload)


def bind(wt=ROOT, base=None, materialize=None):
    base = home_base() if base is None else base
    spec, files, asset, runtime = common(wt, base)
    require(not git(wt, "status", "--porcelain"), "bind requires a clean checkout")
    parent = asset.parent.parent
    link = wt / "LIBERO"
    if link.exists() or link.is_symlink():
        require(link.is_symlink() and os.readlink(link) == str(asset), "existing checkout LIBERO disagrees")
    if not asset.exists():
        require(materialize is not None, "fixed asset missing; use explicit --materialize-from")
        src = Path(materialize).expanduser().resolve(strict=True)
        require(src != wt and not src.is_relative_to(wt), "materialize from a separate complete Git checkout")
        private_dir(parent)
        with lock_dir(parent):
            if not asset.exists():
                require(not asset.parent.exists() and not asset.parent.is_symlink(), "fixed asset location already occupied")
                deploy(parent, src, spec, files)
    require(not asset.parent.stat().st_mode & 0o222, "writable fixed asset directory; do not chmod existing assets")
    verify_tree(asset, files)
    private_dir(runtime)
    with lock_dir(runtime):
        cfgdir = private_dir(runtime / "libero-config")
        match_or_write(cfgdir / "config.yaml", config_bytes(asset))
        match_or_write(runtime / "binding.json", data(receipt(wt, asset)))
        if not link.is_symlink():
            link.symlink_to(asset, target_is_directory=True)
    return binding(wt, base, full=False)
