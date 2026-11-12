"""Real LIBERO remote-CLI smoke. Requires configured LIBERO, not VLA weights.

python -m beyond_eval.tests.integration_remote_libero --output-dir /tmp/remote-smoke
Each model ID uses a scripted CPU backend to test transport and chunk sizes.
This does NOT validate the real model adapter or policy task success.
"""
import json,sys,threading,subprocess,os
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from websockets.sync.server import serve
from beyond_eval.serving.server import make_handler
from beyond_eval.serving.protocol import VERSION,ACTION_SPACE
from beyond_eval.serving.registry import MODELS
from beyond_eval.verify_virtual_timing import check
import argparse
parser=argparse.ArgumentParser(description='Real LIBERO + production remote transport with scripted actions; no VLA weights')
parser.add_argument('--output-dir',type=Path,required=True)
args=parser.parse_args()
root=args.output_dir.resolve()
if root.exists() and any(root.iterdir()): parser.error('Use a new empty output directory')
root.mkdir(parents=True,exist_ok=True)
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
reports=[]
for model,spec in MODELS.items():
 m=dict(protocol_version=VERSION,action_space=ACTION_SPACE,model=model,suite='libero_spatial',checkpoint='scripted_fixture',chunk_size=spec.chunk_size,device='CPU scripted test, no VLA',load_in_4bit=False,contract_sha256='scripted')
 n=spec.chunk_size
 backend=SimpleNamespace(predict=lambda obs,task:np.tile([.05,0,0,0,0,0,-1],(n,1)))
 with serve(make_handler(backend,m),'127.0.0.1',0,compression=None) as server:
  t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
  out=root/model
  cmd=[sys.executable,'-m','beyond_eval.run_benchmark','--model',model,'--policy-url',f'ws://127.0.0.1:{server.socket.getsockname()[1]}','--mode','async','--env-step-ms','10','--control-period-ms','100','--step-budget','env','--max-steps','200','--num-tasks','1','--trials','1','--output-dir',str(out),'--no-save-video']
  with (root/f'{model}.log').open('w') as f:
   result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,cwd=Path(__file__).resolve().parents[2])
  server.shutdown();t.join(3)
 if result.returncode: raise RuntimeError(f'{model}: see log')
 audit=check(out);audit.pop('directory')
 reports.append(dict(model=model,chunk_size=n,audit=audit))
 print(model,audit['pass'],flush=True)
 assert audit['pass']
(root/'summary.json').write_text(json.dumps(dict(scope='Real LIBERO Spatial task0 trial0; 2 seconds, dt10ms, scripted actions via production WebSocket server and CLI; no VLA weights or CUDA evaluation',reports=reports),indent=2)+'\n')
