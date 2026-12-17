"""Exercise the tagged README examples without evaluating arbitrary shell text."""
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile


def main():
    base=Path(__file__).resolve().parent
    root=base.parents[2]
    v=base.parent/'vla.sh'
    doc=(base/'README.md').read_text()
    commands=re.findall(r'^~~~bash ci\n(.*?)^~~~$',doc,flags=re.S|re.M)
    assert commands, 'no README examples'
    count=0
    with tempfile.TemporaryDirectory() as folder:
        env=dict(os.environ,HOME=folder,VLA_RECIPE_DIR=str(Path(folder)/'recipes'),
                 CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
        d=str(Path(folder)/'long')
        for text in commands:
            for line in text.replace('\\\n',' ').splitlines():
                if not line.strip() or line.lstrip().startswith('#'):
                    continue
                command=shlex.split(line)
                assert command[0]=='$V',command
                command=[s.replace('$D',d).replace('$E','experiments/aligned-tail-rtt/examples/vla2')
                         for s in command[1:]]
                if command[0] in ('run','smoke') and '--dry-run' not in command:
                    command.append('--dry-run')
                assert command[0] in {'list','doctor','preview','recipe','plan','status','smoke',
                    'run','audit','report','export','extend'}
                proc=subprocess.run([v,*command,'--json'],env=env,cwd=root,text=True,capture_output=True)
                if command[0]=='doctor':
                    assert proc.returncode==2 and not json.loads(proc.stdout)['ready']
                elif command[0]=='extend' and 'keep' in command:
                    assert proc.returncode==2 and 'no sealed parent calibration' in proc.stderr
                else:
                    assert proc.returncode==0, (command,proc.stderr)
                    data=json.loads(proc.stdout)
                    if command[0]=='plan' and 'long-pilot' in command:
                        assert data['cumulative']=={'B':300,'C':500,'D':700}
                    if command[0]=='plan' and 'paper-grid' in command:
                        assert data['planned']==16800
                    if command[0]=='preview' and '--obs-source' in command:
                        rows = data['preview']
                        assert len(rows)==8 and len({(r['obs_source'],r['obs_delay_actions']) for r in rows})==8
                        assert all(r['actions']==rows[0]['actions'] for r in rows)
                    if command[0]=='plan' and '--obs-source' in command:
                        assert data['planned']==500
                    if command[0]=='plan' and any(x.endswith('/observation.json') for x in command):
                        assert data['planned']==600 and len(data['conditions'])==12
                        assert all(r['wait_policy']=='strict' for r in data['conditions'])
                    if command[0]=='preview' and 'swap-first' in command:
                        assert data['preview'][0]['chunks'][1]==[5,4,6,7]
                    if command[0]=='preview' and '--rtt-file' in command:
                        assert data['preview'][0]['R_ns']==110000000
                    if command[0]=='run' and '--stage' in command:
                        assert data[0]['scope']=={'B':300,'C':500,'D':700}[command[command.index('--stage')+1]]
                print('CPU example PASS:',command,flush=True)
                count+=1
        assert not (Path(d)/'runtime.json').exists()
        assert not (Path(d)/'v2-run.lock').exists()
        for cmd in ['doctor','list','preview','recipe','plan','smoke','run','extend',
                    'status','audit','report','export']:
            subprocess.run([v,cmd,'--help'],cwd=root,env=env,check=True,stdout=subprocess.DEVNULL)
    print('README examples:',count,'; CLI help: 12; live starts: 0')


if __name__=='__main__':
    main()
