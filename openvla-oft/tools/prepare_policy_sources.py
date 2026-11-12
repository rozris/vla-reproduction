#!/usr/bin/env python3
"""Clone pinned official sources into separate directories; never install into a shared venv."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beyond_eval.serving.registry import MODELS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--models', nargs='+', choices=tuple(MODELS), default=list(MODELS))
    p.add_argument('--dry-run', action='store_true')
    args=p.parse_args()
    plans=[]
    for model in args.models:
        spec=MODELS[model]
        if model=='openvla_oft':
            plans.append({'model':model,'source':'bundled OpenVLA-OFT; use its separate environment'})
            continue
        dest=args.root.resolve()/model
        commands=[['git','clone','--no-checkout',spec.repository,str(dest)],
                  ['git','-C',str(dest),'checkout','--detach',spec.revision]]
        plans.append({'model':model,'revision':spec.revision,'commands':commands})
        if args.dry_run: continue
        if dest.exists():
            head=subprocess.check_output(['git','-C',str(dest),'rev-parse','HEAD'],text=True).strip()
            dirty=subprocess.check_output(['git','-C',str(dest),'status','--porcelain'],text=True)
            if head != spec.revision or dirty:
                raise RuntimeError(f'Existing source differs or is modified: {dest}; use a new --root')
            continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        for command in commands: subprocess.run(command,check=True,env={**os.environ,"GIT_LFS_SKIP_SMUDGE":"1"})
    print(json.dumps(plans,indent=2))

if __name__=='__main__': main()
