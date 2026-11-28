"""QuantAssess changing-contract API: exact, classical compression, or TT research."""
import argparse,json,time
import numpy as np
from .benchmark_v6 import prepare,contracts,SEED

class ContractPortfolio:
 """Fixed synthetic adjacent-shock base model, with changing payout contracts.
 Fast modes are empirically validated only for n=8,16,32,64 and the documented
 contract domain; they provide no rigorous per-query approximation guarantee.
 """
 def __init__(self,countries=32,backend='exact',kernel='native'):
  if not isinstance(countries,int) or not 2<=countries<=64:raise ValueError('countries must be an integer 2..64')
  names={'exact':'exact','fast':'tilted2','tensor':'tensor2'}
  if backend not in names:raise ValueError('backend must be exact, fast or tensor')
  if backend!='exact' and countries not in (8,16,32,64):raise ValueError('approximation validated only for 8,16,32,64 countries')
  self.n=countries;self.backend=backend;self.kernel=kernel;t=time.perf_counter()
  self.cores,self._query,self.details=prepare(countries,names[backend],kernel,allow_fallback=True)
  self.setup_seconds=time.perf_counter()-t;self.actual_kernel=getattr(getattr(self._query,"__self__",None),"backend",kernel)
 def evaluate(self,eq_ticks,rain_ticks,threshold_fraction=.5):
  eq=np.asarray(eq_ticks);rain=np.asarray(rain_ticks)
  if eq.shape!=(self.n,) or rain.shape!=(self.n,) or not np.all(np.isfinite(eq)) or not np.all(np.isfinite(rain)) or np.any(eq!=np.floor(eq)) or np.any(rain!=np.floor(rain)):raise ValueError('one finite integer tick value per country required')
  if np.any(eq<1) or np.any(rain<1) or np.any(eq>100) or np.any(rain>100):raise ValueError('payout tick values must be 1..100')
  if not np.isfinite(threshold_fraction) or not 0<=threshold_fraction<=1:raise ValueError('threshold fraction must be 0..1')
  if self.backend!='exact' and (np.any(eq<4) or np.any(eq>10) or np.any(rain<2) or np.any(rain>8) or threshold_fraction not in (.25,.5,.75)):
   raise ValueError('outside empirical approximation domain: use exact backend')
  return self._query(eq.astype(np.int32),rain.astype(np.int32),threshold_fraction)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--countries',type=int,default=32);p.add_argument('--queries',type=int,default=100);p.add_argument('--backend',choices=['exact','fast','tensor'],default='exact');p.add_argument('--kernel',choices=['native','numpy'],default='native');p.add_argument('--seed',type=int,default=SEED);p.add_argument('--verify',action='store_true');a=p.parse_args()
 if not 1<=a.queries<=10000:p.error('queries must be 1..10000')
 jobs=contracts(a.countries,a.queries,a.seed);start=time.perf_counter();model=ContractPortfolio(a.countries,a.backend,a.kernel);results=[model.evaluate(*j) for j in jobs];seconds=time.perf_counter()-start
 out={'software':'QuantAssess','revision':6,'model':'synthetic adjacent-shock base','countries':a.countries,'queries':a.queries,'backend':a.backend,'kernel':model.actual_kernel,'requested_kernel':a.kernel,'setup_seconds':model.setup_seconds,'setup_plus_queries_seconds':seconds,'stored_core_bytes':sum(c.nbytes for c in model.cores),'accuracy_status':'exact float64' if a.backend=='exact' else 'empirical family validation; no per-query guarantee','targets':['expected_loss_usd','all_attachment','strict_exceedance','stop_loss_usd','all_exhaustion'],'first_contract':{'eq_quarter_ticks':jobs[0][0].tolist(),'rain_ticks':jobs[0][1].tolist(),'threshold_fraction':jobs[0][2]},'first_values':results[0][0].tolist(),'max_mass_error':max(x[1]['mass_error'] for x in results),'max_negative_mass':max(x[1]['negative_mass'] for x in results),'model_metadata':model.details}
 if a.verify:
  t=time.perf_counter();ref=ContractPortfolio(a.countries,'exact',a.kernel);exact=np.array([ref.evaluate(*j)[0] for j in jobs]);v=np.array([x[0] for x in results]);err=np.max(abs(v-exact)/np.maximum(abs(exact),np.finfo(float).tiny),axis=0)
  out.update(verification_seconds=time.perf_counter()-t,max_relative_error=err.tolist(),verification_pass=bool(np.all(err<=np.array([.01]*4+[.05]))))
 print(json.dumps(out,indent=2))
