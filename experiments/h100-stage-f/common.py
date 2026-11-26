"""Pinned Stage E source loading and exclusive, reproducible output helpers."""
from __future__ import annotations
import csv
import hashlib
import importlib.util
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
STAGE_E=ROOT/'experiments/h100-physics-hypothesis'
STAGE_E_COMMIT='75b275b9c0a0aab91de6601b11f77658b3af4c75'
EVALUATOR_COMMIT='d1a5db35551d73de2f4b147588d287c25998fe11'
FEATURE_COMMIT='f2736064dc7266d1e805b8567661f8ec932073aa'
CONTROLLER_SHA='cb39a74929a7137dc54a978988c06223f5420dfbd2340a2c04b3bbec62447c76'
RUNNER_SHA='30f8772a5d74d43f75da2f0f50b46c27b65d1aae43f955bd06f69bda034023d4'
PLATFORMS={
 'rtx4090':{'rtt_ms':148.7,'periods_ms':{10:223.,25:111.5,50:55.8}},
 'thor':{'rtt_ms':306.8,'periods_ms':{10:460.1,25:230.1,50:115.}},
 'orin':{'rtt_ms':528.2,'periods_ms':{10:792.2,25:396.1,50:198.1}},
}


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)

def write_csv(path,rows):
    rows=list(rows)
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def read_csv(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def new_output(path):
    path=Path(path).resolve();path.mkdir(parents=True,exist_ok=False);return path

def provenance():
    return dict(git_commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
      working_tree_clean=not bool(subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain'],text=True).strip()),
      python=sys.version,packages={p:importlib.metadata.version(p) for p in ('mujoco','numpy','matplotlib','websockets')},
      stage_e_source_commit=STAGE_E_COMMIT,evaluator_commit=EVALUATOR_COMMIT,
      stage_f_source_sha256={str(p.relative_to(HERE)):digest(p) for p in HERE.rglob('*.py')},
      stage_e_source_sha256={p.name:digest(p) for p in STAGE_E.glob('*.py')},
      command=[sys.executable,*sys.argv])

def load_controller(instrument=True):
    source=STAGE_E/'physics_controller.py'
    if digest(source)!=CONTROLLER_SHA:raise ValueError('Pinned Stage E controller changed')
    sys.path.insert(0,str(ROOT/'openvla-oft'))
    if instrument:
        from instrumentation import instrument_source
        import telemetry
        sys.modules['stage_f_telemetry']=telemetry
        text=instrument_source(source.read_text())
    else:text=source.read_text()
    import types
    name='beyond_eval.stage_f_controller' if instrument else 'beyond_eval.stage_e_original'
    module=types.ModuleType(name);module.__file__=str(source);module.__package__='beyond_eval'
    # No torch/LIBERO/rendering import is needed for this CPU path.
    exec(compile(text,str(source)+'[StageF]' if instrument else str(source),'exec'),module.__dict__)
    return module
