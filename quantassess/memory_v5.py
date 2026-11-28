"""Supplementary memory-only runs: in-process /proc RSS sampling plus tracemalloc.
Times from these instrumented runs are NOT used for performance claims.
"""
import sys,json,time,threading,tracemalloc,subprocess,os
from . import platform_resources as resource
from pathlib import Path
import numpy as np
from .benchmark_v5 import solve

def rss():return int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
def measure(method,n,top):
 baseline=rss();peak=[baseline];done=threading.Event()
 def sample():
  while not done.is_set():peak[0]=max(peak[0],rss());done.wait(.0005)
 thread=threading.Thread(target=sample,daemon=True);thread.start();tracemalloc.start()
 try:
  v,d=solve(method,n,top,'adb-base');peak[0]=max(peak[0],rss());current,tracepeak=tracemalloc.get_traced_memory()
 finally:tracemalloc.stop();done.set();thread.join()
 return {'method':method,'countries':n,'topology':top,'baseline_rss_bytes':baseline,'sampled_peak_rss_bytes':peak[0],'sampled_rss_increase_bytes':max(0,peak[0]-baseline),'traced_peak_allocated_bytes':tracepeak,'traced_retained_bytes':current,'process_hwm_bytes':1024*resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'estimate':v.tolist(),'representation_bytes':d.get('core_bytes')}
if __name__=='__main__':
 if len(sys.argv)>1:print(json.dumps(measure(sys.argv[1],int(sys.argv[2]),sys.argv[3])))
 else:
  results=[];env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
  for n,top,methods in [(8,'adjacent',['Exact network','Optimized classical DP','Factorized uniformization','Original TT','Streaming TT']),(16,'adjacent',['Exact network','Optimized classical DP'])]:
   for method in methods:
    runs=[]
    for rep in range(3):
     r=subprocess.run([sys.executable,"-m","quantassess.memory_v5",method,str(n),top],capture_output=True,text=True,check=True,env=env,timeout=60);runs.append(json.loads(r.stdout))
    results.append({'method':method,'countries':n,'topology':top,'runs':runs,'median_traced_peak_bytes':float(np.median([r['traced_peak_allocated_bytes'] for r in runs])),'median_sampled_rss_increase_bytes':float(np.median([r['sampled_rss_increase_bytes'] for r in runs])),'median_process_hwm_bytes':float(np.median([r['process_hwm_bytes'] for r in runs]))});print(n,method,results[-1]['median_traced_peak_bytes'],flush=True)
    Path('dist/data/memory-v5.json').write_text(json.dumps({'protocol':'Supplementary three fresh memory-only processes per method/case. /proc/self RSS sampled in child; tracemalloc tracks Python/NumPy allocator allocations but excludes untraced native allocations. No instrumented timing used.','results':results},indent=2))
