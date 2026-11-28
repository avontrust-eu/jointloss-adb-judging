"""QuantAssess exact inference CLI. Auto uses optimized classical DP on supported topologies.
The explicit network backend is equivalent latent-variable tensor contraction.
"""
import argparse,json,time
import numpy as np
from .exact_network import solve_network,classical_dp,choose_order
from .tensor_engine import inputs
from .query_cache import LossQueries
from .benchmark import SCENARIOS
class QuantAssess:
 def __init__(self,countries=2,scenario='adb-base',topology='global',backend='auto'):
  if not 2<=countries<=16:raise ValueError('countries must be 2..16 in this bounded release')
  if scenario not in SCENARIOS:raise ValueError('unknown scenario')
  if topology not in ('global','adjacent'):raise ValueError('unsupported topology')
  if backend not in ('auto','network','classical'):raise ValueError('unsupported backend')
  start=time.perf_counter();self.backend='optimized-classical-dp' if backend in ('auto','classical') else 'exact-shock-network'
  if backend=='network':
   e,events,r,revents=inputs(countries,scenario,topology);order=choose_order(countries,events)
   self.values,self.details=solve_network(countries,scenario,topology,order)
  else:self.values,self.details=classical_dp(countries,scenario,topology)
  hist=np.array(self.details['histogram']);self.queries=LossQueries(np.arange(len(hist))*2.5e6,hist)
  self.setup_seconds=time.perf_counter()-start
 def thresholds(self,values):return self.queries.evaluate(values)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--countries',type=int,default=2);p.add_argument('--scenario',default='adb-base',choices=SCENARIOS);p.add_argument('--topology',choices=['global','adjacent'],default='global');p.add_argument('--backend',choices=['auto','network','classical'],default='auto');p.add_argument('--thresholds',type=float,nargs='*',default=[]);a=p.parse_args()
 q=QuantAssess(a.countries,a.scenario,a.topology,a.backend);out={'software':'QuantAssess','revision':5,'backend':q.backend,'countries':a.countries,'scenario':a.scenario,'topology':a.topology,'targets':['expected_loss','all_attach','strict_exceedance_half_principal','stop_loss_half_principal','all_exhausted'],'values':q.values.tolist(),'setup_seconds':q.setup_seconds,'probability_mass':q.details['histogram_mass'],'negative_histogram_mass':q.details['histogram_negative_mass']}
 if a.thresholds:out['threshold_queries']={k:v.tolist() for k,v in q.thresholds(a.thresholds).items()}
 print(json.dumps(out,indent=2))
