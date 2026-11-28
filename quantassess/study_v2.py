"""Reproducible direct-tensor study, strong classical references and resource audit."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,json,subprocess,sys,time,platform
from . import platform_resources as resource
from pathlib import Path
import numpy as np
import scipy
from scipy.stats import t as student_t
from .tensor_engine import inputs,propagate_tt,contract_targets,conditional_targets,dense_uniform,dense_targets,dense
from .benchmark import model,SCENARIOS,run_sampling

def worker(n,scenario,topology,method,rank):
    times=[];last=None
    for _ in range(3):
        start=time.perf_counter();e,ev,r,rv=inputs(n,scenario,topology)
        if method=='Direct TT':
            E,ei=propagate_tt(e,ev,rank);R,ri=propagate_tt(r,rv,rank);v,ci=contract_targets(E,R,scenario)
            info={'eq':ei,'rain':ri,'diagnostics':{k:v for k,v in ci.items() if k!='histogram'},'stored_values':ei['stored_coefficients']+ri['stored_coefficients'],'dense_joint_constructed':False}
        elif method=='Conditional mixture':v,info=conditional_targets(e,ev,r,rv,scenario)
        else:
            E=dense_uniform(e,ev);R=dense_uniform(r,rv);v=dense_targets(E,R,scenario);info={'stored_values':int(E.size+R.size),'dense_joint_constructed':False}
        times.append(time.perf_counter()-start);last=(v,info)
    v,info=last
    # Diagnostics below are outside solve timing. Small factor tensors only, never 10^n joint tensor.
    if method=='Direct TT':
        de,dr=dense(E),dense(R);info['diagnostics']['factor_negative_mass']=float(-de[de<0].sum()-dr[dr<0].sum());info['diagnostics']['minimum_factor_entry']=float(min(de.min(),dr.min()))
        # Pointwise factor reference check for up to five countries; includes clipping-free signed tensors.
        if n<=5:
            re=dense_uniform(e,ev).ravel();rr=dense_uniform(r,rv).ravel();info['diagnostics']['factor_l1_error_sum']=float(abs(de-re).sum()+abs(dr-rr).sum())
    return {'method':method,'rank_cap':rank if method=='Direct TT' else None,'estimate':v.tolist(),'seconds_median':float(np.median(times)),'seconds_min':min(times),'seconds_max':max(times),'seconds_runs':times,'process_peak_rss_mib_including_imports_and_diagnostics':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,'details':info}

def call_worker(n,s,t,m,r=8):
    c=subprocess.run([sys.executable,'-m','quantassess.study_v2','--worker','--countries',str(n),'--scenario',s,'--topology',t,'--method',m,'--rank',str(r)],capture_output=True,text=True,check=True)
    return json.loads(c.stdout)

def study(output=Path('dist/study-v2.json')):
    old=json.loads(Path('dist/results.json').read_text());out={'version':2,'source_status':{'implementation':'Independent public-brief implementation','official_repository':'Not located in attached PDF links or public search; full-precision parity and second example pending'},'timing_protocol':'3 solve runs per fresh subprocess; median/min/max; excludes imports and diagnostic reference construction; includes model input construction, propagation and target contractions. RSS includes imports and validation diagnostics, not isolated solve memory. No shared machine timing guarantee.','environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'platform':platform.platform(),'cpu_model':next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),'unknown'),'visible_logical_cpus':os.cpu_count(),'blas_threads_env':os.environ.get('OPENBLAS_NUM_THREADS'),'quantum_device':None},'cases':[],'sobol':{},'reference_checks':[]}
    specs=[(2,s,'global') for s in SCENARIOS]+[(n,'adb-base','global') for n in [3,5,8]]+[(5,'adb-base','adjacent')]
    for n,s,topology in specs:
        case={'countries':n,'scenario':s,'topology':topology,'official_case':n==2,'full_joint_entries':10**n,'factor_entries':5**n+2**n,'threshold_usd':40e6*n,'definition':'All-country attachment and all-bond exhaustion; countries alternate the two published marginals. Global shocks affect all; adjacent shocks affect each neighboring pair. Per-country marginal rates held fixed. Earthquake/rain independent.','methods':[]}
        # Factorized enumeration is a particularly strong exact baseline at two countries.
        if n<=5:case['methods'].append(call_worker(n,s,topology,'Factorized enumeration'))
        if topology=='global':case['methods'].append(call_worker(n,s,topology,'Conditional mixture'))
        reference=case['methods'][0]['estimate'];case['reference_method']=case['methods'][0]['method'];case['reference']=reference
        if n==2:
            known=np.array(old['scenarios'][s]['exact']);assert np.allclose(reference,known,rtol=1e-10,atol=1e-7)
            out['reference_checks'].append({'scenario':s,'factorized_vs_matrix_exponential_max_scaled_error':float(np.max(abs(np.array(reference)-known)/np.maximum(abs(known),1e-12)))})
        for rank in ([2,4,8,16] if n==8 else ([2,4,8] if s=='adb-base' else [8])):case['methods'].append(call_worker(n,s,topology,'Direct TT',rank))
        for row in case['methods']:
            err=abs(np.array(row['estimate'])-reference);row['absolute_error']=err.tolist();row['relative_error']=(err/np.maximum(abs(np.array(reference)),1e-15)).tolist();row['tail_gate_pass']=bool(row['relative_error'][4]<=.05 and max(row['relative_error'][:4])<=.01)
        out['cases'].append(case);print('completed',n,s,topology,[(m['method'],m['rank_cap'],round(m['seconds_median'],4),max(m['relative_error'])) for m in case['methods']],flush=True)
    # Matched total path budget: each reported Sobol estimate averages 8 independent scrambles.
    # Sixteen macro-replicates permit RMSE and descriptive interval coverage.
    for s in SCENARIOS:
        p,term,F=model(s);ref=term@F;items=[]
        for total in [1024,4096,16384]:
            means=[];intervals=[];timings=[]
            for macro in range(16):
                start=time.perf_counter();est=np.array([run_sampling(p,F,'Sobol',total//8,20000+macro*8+j) for j in range(8)]);mean=est.mean(axis=0);half=student_t.ppf(.975,7)*est.std(axis=0,ddof=1)/np.sqrt(8);means.append(mean);intervals.append([mean-half,mean+half]);timings.append(time.perf_counter()-start)
            means=np.array(means);ci=np.array(intervals);items.append({'total_paths_per_estimate':total,'paths_per_scramble':total//8,'scrambles':8,'macro_replicates':16,'annual_draws_per_estimate':3*total,'mean':means.mean(axis=0).tolist(),'rmse':np.sqrt(((means-ref)**2).mean(axis=0)).tolist(),'replicate_sd':means.std(axis=0,ddof=1).tolist(),'example_seed_start':20000,'example_estimate':means[0].tolist(),'example_95_t_interval':ci[0].tolist(),'interval_coverage_count_of_16':((ci[:,0]<=ref)&(ci[:,1]>=ref)).sum(axis=0).tolist(),'seconds_median':float(np.median(timings)),'seconds_min':min(timings),'seconds_max':max(timings)})
        out['sobol'][s]=items
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out,indent=2))
    print(f'WROTE {output}',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');p.add_argument('--countries',type=int,default=2);p.add_argument('--scenario',default='adb-base');p.add_argument('--topology',default='global');p.add_argument('--method',default='Direct TT');p.add_argument('--rank',type=int,default=8)
    p.add_argument('--output', type=Path, default=Path('dist/study-v2.json'))
    a=p.parse_args()
    if a.countries<2 or a.countries>8:p.error('countries must be 2 through 8 for this bounded prototype')
    if a.rank<1 or a.rank>32:p.error('rank must be 1 through 32')
    if a.scenario not in SCENARIOS:p.error('unknown scenario')
    if a.topology not in ['global','adjacent']:p.error('topology must be global or adjacent')
    if a.method not in ['Direct TT','Conditional mixture','Factorized enumeration']:p.error('unknown method')
    if a.method=='Conditional mixture' and a.topology!='global':p.error('conditional-mixture baseline supports global shocks only')
    if a.worker:print(json.dumps(worker(a.countries,a.scenario,a.topology,a.method,a.rank)))
    else:study(a.output)
