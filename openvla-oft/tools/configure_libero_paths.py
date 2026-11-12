#!/usr/bin/env python3
"""Create LIBERO config without interactive import or overwriting an existing config."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--libero-root',type=Path,required=True,help='Bundled LIBERO/libero/libero directory')
    p.add_argument('--config-dir',type=Path,required=True)
    args=p.parse_args()
    base=args.libero_root.resolve()
    for name in ('bddl_files','init_files','assets'):
        if not (base/name).is_dir(): p.error(f'Missing LIBERO directory: {base/name}')
    config={"benchmark_root":str(base),"bddl_files":str(base/'bddl_files'),
            "init_states":str(base/'init_files'),"assets":str(base/'assets'),
            "datasets":str(base.parent/'datasets')}
    args.config_dir.mkdir(parents=True,exist_ok=True)
    dest=args.config_dir/'config.yaml'
    if dest.exists():
        print(f'Existing configuration preserved: {dest}')
        return
    with dest.open('x') as file: json.dump(config,file,indent=2)
    print(dest.resolve())

if __name__=='__main__': main()
