"""Fresh-process measurements with externally sampled RSS and independent validation."""
import os,sys,json,time,argparse,subprocess,platform
from . import platform_resources as resource
from pathlib import Path
import numpy as np
import scipy
from .tensor_engine import inputs,conditional_targets,dense_uniform,dense_targets
from .research_v4 import candidate
from .exact_network import solve_network,classical_dp,assess_order
METHODS=['Exact network','Optimized classical DP','Original conditional','Factorized uniformization','Original TT','Streaming TT']
def solve(method,n,top,scenario):
 if method=='Exact network':return solve_network(n,scenario,top)
 if method=='Optimized classical DP':return classical_dp(n,scenario,top)
 if method=='Original conditional':
  e,ev,r,rv=inputs(n,scenario,top);v,d=conditional_targets(e,ev,r,rv,scenario);return v,d
 if method=='Factorized uniformization':
  e,ev,r,rv=inputs(n,scenario,top);E=dense_uniform(e,ev);R=dense_uniform(r,rv);v=dense_targets(E,R,scenario)
  return v,{'core_bytes':E.nbytes+R.nbytes}
 res=candidate(n,top,16 if n>=8 else 8,method=='Streaming TT')
 v,E,R,ei,ri,di=res
 return v,{'core_bytes':sum(c.nbytes for c in E+R),'histogram_mass':di['histogram_mass'],'histogram_negative_mass':di['histogram_negative_mass']}
def worker(a):
 print('READY',flush=True);sys.stdin.readline();before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 t=time.perf_counter();v,d=solve(a.method,a.n,a.top,a.scenario);elapsed=time.perf_counter()-t
 d.pop('histogram',None)
 print(json.dumps({'seconds':elapsed,'estimate':v.tolist(),'details':d,'process_hwm_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'hwm_increment_kib':max(0,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss-before)}),flush=True)
def run_one(method,n,top,scenario):
 def rss(pid):
  try:return int(Path(f'/proc/{pid}/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
  except (FileNotFoundError,ProcessLookupError,IndexError):return 0
 env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
 cmd=[sys.executable,"-m","quantassess.benchmark_v5",'--worker','--method',method,'--n',str(n),'--top',top,'--scenario',scenario]
 p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
 line=p.stdout.readline()
 if line.strip()!='READY':raise RuntimeError(line+p.stderr.read())
 base=rss(p.pid);peak=base;start=time.monotonic();samples=0
 p.stdin.write('go\n');p.stdin.flush();p.stdin.close()
 while p.poll() is None:
  peak=max(peak,rss(p.pid));samples+=1
  if time.monotonic()-start>30:p.kill();p.wait();return {'status':'timeout','limit_seconds':30}
  if peak>1024**3:p.kill();p.wait();return {'status':'memory_limit','limit_bytes':1024**3}
  time.sleep(.001)
 stdout=p.stdout.read();err=p.stderr.read()
 if p.returncode:return {'status':'error','error':err[-1000:]}
 result=json.loads(stdout);result.update(status='ok',rss_baseline_bytes=base,rss_sampled_peak_bytes=peak,rss_sampled_increase_bytes=max(0,peak-base),rss_sample_count=samples)
 if base==0:
  result.update(rss_baseline_bytes=None,rss_sampled_peak_bytes=None,rss_sampled_increase_bytes=None,rss_status='External child RSS unavailable in this sandbox')
 return result

def main():
 cases=[(2,'global',s) for s in ['adb-base','adb-independent','adb-common-shock','adb-rain-stress','adb-rain-cover']]+[(n,top,'adb-base') for n in [5,8,12,16] for top in ['global','adjacent']]
 out={'revision':5,'protocol':'docs/EXPERIMENT_V5.md','environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform(),'cpu':next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'threads':1},'cases':[]}
 rng=np.random.default_rng(20261105)
 for n,top,s in cases:
  methods=['Exact network','Optimized classical DP']
  if top=='global':methods+=['Original conditional']
  if n<=8:methods+=['Factorized uniformization']
  if s=='adb-base' and n<=8:methods+=['Original TT','Streaming TT']
  row={'countries':n,'topology':top,'scenario':s,'methods':[]};runs={m:[] for m in methods};failed=set()
  # Interleave methods in seeded random order; no concurrent solver workers.
  for rep in range(10):
   for m in rng.permutation(methods):
    if m in failed:continue
    r=run_one(m,n,top,s);runs[m].append(r)
    if r['status']!='ok':failed.add(m)
  reference=next((runs[m][0]['estimate'] for m in ['Factorized uniformization','Original conditional','Optimized classical DP'] if m in runs and runs[m][0]['status']=='ok'),None)
  row['reference']=reference
  for m in methods:
   valid=[r for r in runs[m] if r['status']=='ok'];summary={'method':m,'runs':runs[m]}
   if valid:
    ts=np.array([r['seconds'] for r in valid]);ref=np.array(reference);errors=np.array([abs(np.array(r['estimate'])-ref) for r in valid]);rel=errors/np.maximum(abs(ref),1e-300)
    summary.update(median_s=float(np.median(ts)),min_s=float(ts.min()),max_s=float(ts.max()),max_absolute_errors=errors.max(axis=0).tolist(),max_relative_errors=rel.max(axis=0).tolist(),median_rss_increase_bytes=float(np.median([r['rss_sampled_increase_bytes'] for r in valid])) if all(r['rss_sampled_increase_bytes'] is not None for r in valid) else None,median_process_peak_bytes=float(np.median([r['rss_sampled_peak_bytes'] for r in valid])) if all(r['rss_sampled_peak_bytes'] is not None for r in valid) else None,valid_accuracy=bool(np.all(rel[:,:4]<=.01) and np.all(rel[:,4]<=.05)))
   row['methods'].append(summary)
  out['cases'].append(row);Path('dist/data/benchmark-v5.json').write_text(json.dumps(out,indent=2));print(n,top,s,[(m['method'],round(m.get('median_s',0)*1000,3)) for m in row['methods']],flush=True)
 out['orders']=[assess_order(8,o) for o in [list(range(8)),list(reversed(range(8))),[0,2,4,6,1,3,5,7]]]
 out['orders'][-1]['solve_status']='Rejected before allocation by 128 MiB paired-core guard'
 for row in out['cases']:
  candidate_row=next(m for m in row['methods'] if m['method']=='Exact network');ct=np.array([r['seconds'] for r in candidate_row['runs'] if r['status']=='ok'])
  comparisons=[]
  for m in row['methods']:
   if m['method'] in ['Exact network','Original TT','Streaming TT'] or 'median_s' not in m:continue
   bt=np.array([r['seconds'] for r in m['runs'] if r['status']=='ok']);ratios=np.median(rng.choice(bt,(10000,len(bt))),axis=1)/np.median(rng.choice(ct,(10000,len(ct))),axis=1);ci=np.quantile(ratios,[.025,.975])
   comparisons.append({'baseline':m['method'],'speedup':m['median_s']/candidate_row['median_s'],'bootstrap95':ci.tolist(),'timing_gate_pass':bool(ci[0]>1.25 and candidate_row['valid_accuracy'])})
  row['comparisons']=comparisons
 out['limitations']=['RSS sampled externally every 1 ms; short peaks can be missed. RSS includes allocator retention and runtime, not exact solver allocation.','Exact network is equivalent to classical latent-count elimination. Optimized classical DP must remain in every comparison.','Inputs use the existing global/adjacent synthetic models. No real-world calibration or official repository parity is claimed.','Factorized reference omitted above 8 countries by predeclared resource limit; no fictitious measured speedups for omitted cases.']
 Path('dist/data/benchmark-v5.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');p.add_argument('--method',choices=METHODS);p.add_argument('--n',type=int,default=2);p.add_argument('--top',default='global');p.add_argument('--scenario',default='adb-base');a=p.parse_args()
 worker(a) if a.worker else main()
