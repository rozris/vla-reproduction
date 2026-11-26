#!/usr/bin/env python3
"""Keep compile prewarm and request inference on one persistent Python thread.
The pinned Codex wrapper and evaluator remain unchanged. No eager fallback.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import sys
import threading
import traceback
from unittest.mock import patch


def guarded_call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        raise


def adapt_apply(original, executor):
    def apply(backend, compile_mode="off", **kwargs):
        if compile_mode == "off":
            return original(backend, compile_mode, **kwargs)

        def prewarm():
            print("COMPILE PREWARM worker thread:", threading.get_ident(), flush=True)
            return guarded_call(original, backend, compile_mode, **kwargs)

        info = executor.submit(prewarm).result()
        predict, synchronize = backend.predict, backend.synchronize
        first_request = True

        def invoke_predict(*args, **kw):
            nonlocal first_request
            if first_request:
                print("COMPILE SERVING worker thread:", threading.get_ident(), flush=True)
                first_request = False
            return guarded_call(predict, *args, **kw)

        def threaded_predict(*args, **kw):
            return executor.submit(invoke_predict, *args, **kw).result()

        def threaded_sync(*args, **kw):
            return executor.submit(guarded_call, synchronize, *args, **kw).result()

        backend.predict = threaded_predict
        backend.synchronize = threaded_sync
        info.update(compile_execution_thread="single_persistent_worker",
                    compile_thread_adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        return info
    return apply


def main():
    # First argument is the exact pinned compile_wrapper.py selected by the launcher.
    wrapper_path = Path(sys.argv[1]).resolve()
    if wrapper_path.name != "compile_wrapper.py" or not wrapper_path.is_file():
        raise ValueError("Expected pinned compile_wrapper.py")
    sys.path.insert(0, str(wrapper_path.parent))
    import compile_wrapper
    if Path(compile_wrapper.__file__).resolve() != wrapper_path:
        raise RuntimeError("Unexpected compile wrapper import")
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="stage-e-compile") as worker:
        with patch.object(compile_wrapper, "apply_torch_compile",
                          adapt_apply(compile_wrapper.apply_torch_compile, worker)):
            return compile_wrapper.main(sys.argv[2:])


if __name__ == "__main__":
    raise SystemExit(main())
