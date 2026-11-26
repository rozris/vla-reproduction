#!/usr/bin/env python3
"""CPU preflight: real MuJoCo tests plus unchanged Stage E queue/guard tests."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from common import HERE,ROOT,STAGE_E,new_output,write_json,provenance
from run_stage_f import load_runner


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--full',action='store_true',help='Also run the unchanged closed-loop and H100 helper tests')
    a=p.parse_args(argv);out=new_output(a.output_dir);env=os.environ.copy()
    env['CUDA_VISIBLE_DEVICES']='-1';env['MPLCONFIGDIR']=str(out/'matplotlib-cache')
    env['XDG_CACHE_HOME']=str(out/'xdg-cache');env['MUJOCO_GL']='disable'
    report=[]
    with tempfile.TemporaryDirectory(prefix='stage-f-preflight-') as d:
        overlay=Path(d)/'stage-e-original-overlay'
        module=load_runner({10:223.,25:111.5,50:55.8})
        module.original_stage_e_build(ROOT,overlay)
        jobs=[('stage_f',HERE/'tests',ROOT),('stage_e_unchanged',STAGE_E,ROOT)]
        if a.full:jobs += [('closed_loop_unchanged',ROOT/'openvla-oft/beyond_eval/tests',ROOT/'openvla-oft'),
                          ('h100_helpers_unchanged',ROOT/'tools/h100/tests',ROOT)]
        for name,folder,cwd in jobs:
            runenv=dict(env)
            runenv['PYTHONPATH']=os.pathsep.join(map(str,(overlay,ROOT/'openvla-oft',STAGE_E,HERE,ROOT/'experiments/h100-4patterns'))) if name=='stage_e_unchanged' else str(ROOT/'openvla-oft')
            proc=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(folder),'-p','test_*.py','-v'],
                cwd=cwd,env=runenv,text=True,capture_output=True)
            text=proc.stdout+proc.stderr
            with (out/(name+'.log')).open('x') as f:f.write(text)
            counts=re.findall(r'Ran (\d+) tests?',text)
            report.append(dict(name=name,returncode=proc.returncode,tests=int(counts[-1]) if counts else None))
            print(name,proc.returncode,counts[-1] if counts else 'no count',flush=True)
    write_json(out/'preflight.json',{'pass':all(r['returncode']==0 for r in report),'jobs':report,
                                   'compute':'CPU only, no renderer, CUDA_VISIBLE_DEVICES=-1',**provenance()})
    return 0 if all(r['returncode']==0 for r in report) else 1

if __name__=='__main__':raise SystemExit(main())
