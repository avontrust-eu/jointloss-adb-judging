"""Separate memory-only study; native workspace and tracemalloc are separate."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,time,threading,json,subprocess,sys,tracemalloc
from . import platform_resources as resource
from pathlib import Path
import numpy as np
from .benchmark_v6 import prepare,contracts
ROOT=Path(__file__).resolve().parents[1]

def rss():return int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
def run(n,m):
 jobs=contracts(n,100);baseline=rss();samples=[baseline];stop=threading.Event()
 def monitor():
  while not stop.wait(.0005):samples.append(rss())
 th=threading.Thread(target=monitor);th.start();tracemalloc.start();C,fn,meta=prepare(n,m);workspace=0
 for j in jobs:
  v,d=fn(*j);workspace=max(workspace,d.get('native_workspace_bytes',0))
 tracked=tracemalloc.get_traced_memory()[1];tracemalloc.stop();samples.append(rss());stop.set();th.join()
 return {'tracked_python_numpy_peak_bytes':tracked,'native_workspace_bytes':workspace,'stored_core_bytes':sum(c.nbytes for c in C),'rss_baseline_bytes':baseline,'sampled_peak_rss_bytes':max(samples),'sampled_rss_increase_bytes':max(samples)-baseline,'process_highwater_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'samples':len(samples)}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');p.add_argument('--countries',type=int);p.add_argument('--method');a=p.parse_args()
 if a.worker:print(json.dumps(run(a.countries,a.method)));raise SystemExit
 out={'scope':'Three fresh instrumented processes; traced allocations exclude native C workspace, reported separately. RSS includes allocator effects; no instrumented time claims.','results':[]}
 for n in (16,64):
  for m in ('exact','tilted2','tensor2'):
   reps=[json.loads(subprocess.check_output([sys.executable,"-m","quantassess.memory_v6",'--worker','--countries',str(n),'--method',m],text=True)) for _ in range(3)]
   out['results'].append({'countries':n,'method':m,'runs':reps,'medians':{k:float(np.median([r[k] for r in reps])) for k in reps[0]}})
 (ROOT/'dist'/'memory-v6.json').write_text(json.dumps(out,indent=2));print('memory complete')
