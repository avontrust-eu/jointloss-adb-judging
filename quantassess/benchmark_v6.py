"""Frozen v6 changing-contract accuracy/cost study; see docs/EXPERIMENT_V6.md."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import argparse,json,time,subprocess,sys,platform,hashlib
from . import platform_resources as resource
from pathlib import Path
import numpy as np,scipy
from .compressed_queries import classical_cache,binned_classical_cache,weighted_tensor_cache,query,contracts
from .native_queries import NativeQueries,build
ROOT=Path(__file__).resolve().parents[1]
METHODS=['exact','clip2','bin2','bin3','tilted2','tensor2']
COUNTRIES=[8,16,32,64];PREFIX=[1,10,100,1000];SEED=20261106

def prepare(n,method,kernel='native',allow_fallback=False):
 meta={}
 if method=='exact':C=classical_cache(n)
 elif method=='clip2':C=classical_cache(n,max_count=2)
 elif method=='bin2':C=binned_classical_cache(n,2)
 elif method=='bin3':C=binned_classical_cache(n,3)
 elif method=='tilted2':C=binned_classical_cache(n,2,tilt=.35)
 elif method=='tensor2':C,meta=weighted_tensor_cache(n,theta=.30)
 else:raise ValueError(method)
 if kernel=='native':fn=NativeQueries(C,allow_fallback=allow_fallback).query
 elif kernel=='numpy':fn=lambda *args:query(C,*args)
 else:raise ValueError(kernel)
 return C,fn,meta

def extra_contracts(n,fraction=.75):
 jobs=[]
 for e,r in [(4,2),(4,8),(10,2),(10,8)]:jobs.append((np.full(n,e),np.full(n,r),fraction))
 jobs.extend([(np.resize([4,10],n),np.resize([8,2],n),fraction),(np.resize([10,4],n),np.resize([2,8],n),fraction)])
 return jobs

def worker(n,method,kernel):
 jobs=contracts(n,1000,SEED);start=time.perf_counter();C,fn,meta=prepare(n,method,kernel);setup=time.perf_counter()-start;prefix={};checksum=0.;workspace=0
 for k,j in enumerate(jobs,1):
  v,diag=fn(*j);checksum+=v[0];workspace=max(workspace,diag.get('native_workspace_bytes',0))
  if k in PREFIX:prefix[str(k)]=time.perf_counter()-start
 return {'setup_s':setup,'prefix_total_s':prefix,'query_1000_s':prefix['1000']-setup,'checksum':checksum,'stored_core_bytes':sum(c.nbytes for c in C),'native_workspace_bytes':workspace,'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'meta':meta}

def validation(n):
 jobs=contracts(n,1000,SEED)+extra_contracts(n);_,ref,_=prepare(n,'exact','numpy');exact=np.array([ref(*j)[0] for j in jobs]);out={}
 for method in METHODS:
  C,fn,meta=prepare(n,method);values=[];masserr=0;neg=0
  for j in jobs:
   v,d=fn(*j);values.append(v);masserr=max(masserr,d['mass_error']);neg=max(neg,d['negative_mass'])
  values=np.array(values);absolute=abs(values-exact);relative=absolute/np.maximum(abs(exact),np.finfo(float).tiny)
  err=relative.max(axis=0);valid=bool(np.all(err<=np.array([.01]*4+[.05])) and masserr<=1e-10 and neg<=1e-10 and all(c.min()>=0 for c in C))
  # OOD is recorded, never folded silently into the supported gate.
  ood=extra_contracts(n,.9);oexact=np.array([ref(*j)[0] for j in ood]);ov=np.array([fn(*j)[0] for j in ood]);oe=np.max(abs(ov-oexact)/np.maximum(abs(oexact),np.finfo(float).tiny),axis=0)
  out[method]={'valid':valid,'max_relative_error':err.tolist(),'max_absolute_error':absolute.max(axis=0).tolist(),'worst_contract_index':np.argmax(relative,axis=0).tolist(),'mass_error':float(masserr),'negative_mass':float(neg),'minimum_core_entry':float(min(c.min() for c in C)),'ood_90pct_max_relative_error':oe.tolist(),'meta':meta}
 return {'countries':n,'contracts':len(jobs),'reference_min':exact.min(axis=0).tolist(),'reference_max':exact.max(axis=0).tolist(),'methods':out}

def ratio_ci(a,b):
 rng=np.random.default_rng(SEED);a=np.array(a);b=np.array(b);ra=np.median(rng.choice(a,(10000,len(a)),replace=True),axis=1);rb=np.median(rng.choice(b,(10000,len(b)),replace=True),axis=1)
 return {'ratio':float(np.median(a)/np.median(b)),'ci95':np.quantile(ra/rb,[.025,.975]).tolist()}

def summarize(d):
 rows=[]
 for n in COUNTRIES:
  val=next(v for v in d['validation'] if v['countries']==n)['methods']
  for q in PREFIX:
   group=[r for r in d['runs'] if r['countries']==n and str(q) in r['result']['prefix_total_s']]
   configs=sorted(set((r['method'],r['kernel']) for r in group));med={};times={}
   for m,k in configs:
    arr=[r['result']['prefix_total_s'][str(q)] for r in group if r['method']==m and r['kernel']==k];times[m+':'+k]=arr;med[m+':'+k]=float(np.median(arr))
   exactkey=min([k for k in med if k.startswith('exact:')],key=med.get)
   validkeys=[k for k in med if val[k.split(':')[0]]['valid']];bestkey=min(validkeys,key=med.get);classicalkeys=[k for k in validkeys if not k.startswith('tensor2:')];bestclassical=min(classicalkeys,key=med.get)
   ttkey=min([k for k in med if k.startswith('tensor2:')],key=med.get)
   rows.append({'countries':n,'queries':q,'median_total_s':med,'best_valid':bestkey,'best_classical':bestclassical,'best_vs_exact':ratio_ci(times[exactkey],times[bestkey]),'tensor_vs_best_classical':ratio_ci(times[bestclassical],times[ttkey]),'best_exact':exactkey,'best_tensor':ttkey})
 d['summary']=rows

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');p.add_argument('--countries',type=int);p.add_argument('--method',choices=METHODS);p.add_argument('--kernel',choices=['native','numpy'],default='native');p.add_argument('--out',default=str(ROOT/'dist'/'benchmark-v6.json'));a=p.parse_args()
 if a.worker:print(json.dumps(worker(a.countries,a.method,a.kernel)));raise SystemExit
 compiler=build(require_native=True);cpu=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown')
 d={'software':'QuantAssess','revision':6,'protocol_sha256':hashlib.sha256((ROOT/'docs/EXPERIMENT_V6.md').read_bytes()).hexdigest(),'date':'2026-11-06','seed':SEED,'hardware':{'cpu':cpu,'platform':platform.platform(),'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'threads':1},'compiler':compiler,'validation':[],'runs':[]}
 dest=Path(a.out)
 for n in COUNTRIES:
  d['validation'].append(validation(n));dest.write_text(json.dumps(d,indent=2));print('validated',n,{m:v['valid'] for m,v in d['validation'][-1]['methods'].items()},flush=True)
 # NumPy control uses three full fresh processes; native confirmation uses ten.
 tasks=[(n,m,'native',rep) for rep in range(10) for n in COUNTRIES for m in METHODS]+[(n,m,'numpy',rep) for rep in range(3) for n in COUNTRIES for m in METHODS]
 np.random.default_rng(SEED).shuffle(tasks)
 for i,(n,m,k,rep) in enumerate(tasks):
  r=subprocess.run([sys.executable,"-m","quantassess.benchmark_v6",'--worker','--countries',str(n),'--method',m,'--kernel',k],capture_output=True,text=True,check=True)
  d['runs'].append({'countries':n,'method':m,'kernel':k,'repeat':rep,'result':json.loads(r.stdout)});dest.write_text(json.dumps(d,indent=2))
  if i%12==0:print('timing',i+1,'/',len(tasks),flush=True)
 summarize(d);dest.write_text(json.dumps(d,indent=2));print('COMPLETE',str(dest),flush=True)
