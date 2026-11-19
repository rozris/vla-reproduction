#!/usr/bin/env python3
"""Create an isolated evaluator copy with inference-clock freeze ablation."""
from pathlib import Path
import shutil, subprocess, hashlib, json
PIN="d1a5db35551d73de2f4b147588d287c25998fe11"
def edit(path, old, new):
    s=path.read_text()
    if s.count(old)!=1: raise RuntimeError("Unexpected source layout: "+str(path))
    path.write_text(s.replace(old,new,1))
def build(repo,out):
    repo,out=Path(repo).resolve(),Path(out).resolve()
    actual=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
    if actual!=PIN: raise RuntimeError("Expected pinned source "+PIN+", found "+actual)
    if out.exists(): raise FileExistsError(out)
    shutil.copytree(repo/"openvla-oft"/"beyond_eval",out/"beyond_eval",ignore=shutil.ignore_patterns("__pycache__","*.pyc",".pytest_cache","results"))
    t=out/"beyond_eval"
    edit(t/"run_benchmark.py",
         '    parser.add_argument("--hold-between", choices=("zero_delta", "repeat_last", "hold_target"),',
         '    parser.add_argument("--inference-clock", choices=("replay", "freeze"), default="replay")\n'
         '    parser.add_argument("--hold-between", choices=("zero_delta", "repeat_last", "hold_target"),')
    edit(t/"run_benchmark.py",
         '    args = options()\n    if args.output_dir.exists()',
         '    args = options()\n'
         '    os.environ["H100_INFERENCE_FREEZE_MODE"] = "1" if args.inference_clock == "freeze" else "0"\n'
         '    if args.output_dir.exists()')
    edit(t/"virtual_controller.py",
         'from dataclasses import dataclass\n','from dataclasses import dataclass, replace\nimport os\n')
    edit(t/"virtual_controller.py",
         '                               validate_positive)\n\n\n@dataclass',
         '                               validate_positive)\n\n'
         '_schedule_original = schedule_prediction\n'
         'def schedule_prediction(**kwargs):\n'
         '    event = _schedule_original(**kwargs)\n'
         '    if os.environ.get("H100_INFERENCE_FREEZE_MODE") == "1":\n'
         '        return replace(event, ready_time_s=event.available_time_s)\n'
         '    return event\n\n\n@dataclass')
    edit(t/"virtual_controller.py",
         "'virtual_time_semantics': 'measured_inference_replayed_simulation_compute_excluded',",
         "'virtual_time_semantics': ('inference_host_duration_excluded_from_robot_virtual_time' "
         "if os.environ.get('H100_INFERENCE_FREEZE_MODE') == '1' "
         "else 'measured_inference_replayed_simulation_compute_excluded'),")
    edit(t/"verify_virtual_timing.py",
         "        expected_ready = available + (value(pred,'virtual_inference_pipeline_ms') + value(pred,'virtual_transport_ms')) / 1000",
         "        expected_ready = (available if cfg.get('inference_clock') == 'freeze' else "
         "available + (value(pred,'virtual_inference_pipeline_ms') + value(pred,'virtual_transport_ms')) / 1000)")
    hashes={p:hashlib.sha256((t/p).read_bytes()).hexdigest() for p in ("run_benchmark.py","virtual_controller.py","verify_virtual_timing.py")}
    (out/"overlay_manifest.json").write_text(json.dumps({"source_commit":PIN,"overlay_sha256":hashes},indent=2))
    return out
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--repo",required=True)
    p.add_argument("--overlay",required=True)
    a=p.parse_args()
    print(build(a.repo,a.overlay))
