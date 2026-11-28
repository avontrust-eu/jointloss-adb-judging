"""Identical cached threshold queries for tensor and classical loss histograms."""
import numpy as np
class LossQueries:
 def __init__(self,losses,probabilities):
  order=np.argsort(losses);self.x=np.asarray(losses)[order];p=np.asarray(probabilities)[order]
  self.tail_p=np.r_[np.cumsum(p[::-1])[::-1],0.]
  self.tail_loss=np.r_[np.cumsum((p*self.x)[::-1])[::-1],0.]
 def evaluate(self,thresholds):
  t=np.asarray(thresholds);i=np.searchsorted(self.x,t,side='right')
  return {'strict_exceedance':self.tail_p[i],'stop_loss':self.tail_loss[i]-t*self.tail_p[i]}
if __name__=='__main__':
 import json,time
 from pathlib import Path
 from .benchmark import model
 from .research_v4 import candidate
 t=time.perf_counter();p,term,F=model('adb-base');classic=LossQueries(F[:,0],term);cs=time.perf_counter()-t
 t=time.perf_counter();res=candidate(2,'global',8);h=np.array(res[-1]['histogram']);tensor=LossQueries(np.arange(len(h))*2.5e6,h);ts=time.perf_counter()-t
 rows=[]
 for count in [1,10,100,1000]:
  thresholds=np.linspace(0,160e6,count);a=classic.evaluate(thresholds);b=tensor.evaluate(thresholds)
  for key in a:np.testing.assert_allclose(a[key],b[key],rtol=1e-8,atol=1e-7)
  row={'queries':count}
  for name,obj,setup in [('classical',classic,cs),('tensor',tensor,ts)]:
   times=[]
   for _ in range(100):t=time.perf_counter();obj.evaluate(thresholds);times.append(time.perf_counter()-t)
   row[name]={'setup_s':setup,'batch_median_s':float(np.median(times)),'total_s':setup+float(np.median(times))}
  rows.append(row)
 Path('dist/data/query-v4.json').write_text(json.dumps({'scope':'Two-country threshold queries with identical suffix caches; construction measured once, batches 100 times. No advantage claim.', 'rows':rows},indent=2))
