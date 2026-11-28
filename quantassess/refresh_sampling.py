"""Retain matched total budgets and report per-estimate timing for all samplers."""
import argparse
import json,time
import numpy as np
from pathlib import Path
from scipy.stats import t as student_t
from .benchmark import model,SCENARIOS,run_sampling
def refresh_study(p):
    out=json.loads(p.read_text());out['sampling_v2']={}
    for s in SCENARIOS:
     annual,term,F=model(s);ref=term@F;rows=[]
     for budget in [1024,4096,16384]:
      sob=next(x for x in out['sobol'][s] if x['total_paths_per_estimate']==budget)
      for method in ['Monte Carlo','Sobol (8 scrambles)','Stratified','Importance']:
       if method.startswith('Sobol'):
        row=dict(sob);row['method']=method;rows.append(row);continue
       estimates=[];timings=[]
       for seed in range(1000,1016):
        t=time.perf_counter();estimates.append(run_sampling(annual,F,method,budget,seed));timings.append(time.perf_counter()-t)
       estimates=np.array(estimates);avg=estimates.mean(axis=0);sd=estimates.std(axis=0,ddof=1);half=student_t.ppf(.975,15)*sd/4
       rows.append({'method':method,'total_paths_per_estimate':budget,'annual_draws_per_estimate':3*budget,'macro_replicates':16,'mean':avg.tolist(),'rmse':np.sqrt(((estimates-ref)**2).mean(axis=0)).tolist(),'replicate_sd':sd.tolist(),'mean_95_t_interval_across_replicates':[(avg-half).tolist(),(avg+half).tolist()],'seconds_median':float(np.median(timings)),'seconds_min':min(timings),'seconds_max':max(timings),'seeds':list(range(1000,1016))})
     out['sampling_v2'][s]=rows
    for case in out['cases']:
     for row in case['methods']:
      diagnostics=row['details'].get('diagnostics',{})
      row['probability_checks_pass']=bool(diagnostics.get('factor_negative_mass',0)<=1e-10 and diagnostics.get('histogram_negative_mass',0)<=1e-10 and abs(diagnostics.get('histogram_mass',1)-1)<=1e-10)
      row['combined_gate_pass']=row['tail_gate_pass'] and row['probability_checks_pass']
    out['acceptance_gate']='<=5% relative error in all-bond exhaustion, <=1% in other targets, negative factor/histogram mass <=1e-10 and mass error <=1e-10. Numerical acceptance only, not advantage.'
    p.write_text(json.dumps(out,indent=2));print('Refreshed sampling, probability gates, timings.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=Path('dist/study-v2.json'),
                        help='Study JSON to refresh in place')
    refresh_study(parser.parse_args().study)
