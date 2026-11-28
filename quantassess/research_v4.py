"""Bounded research benchmark: optimized TT and tensor-guided importance sampling.
The sampling pilot enumerates 100 annual states; no scalable sampling claim.
"""
import json,time,platform
from . import platform_resources as resource
from pathlib import Path
import numpy as np
from scipy.stats import poisson
from .benchmark import model,tt,evaluate_paths
from .tensor_engine import inputs,delta,add,rounding,mass,propagate_tt,contract_targets,dense,conditional_targets,dense_uniform,dense_targets

def propagate_streaming(mats,events,rank=8,years=3,tail=1e-14):
    """Round after each event addition to bound transient ranks. Extra error is tested."""
    nu=sum(r for r,g in events);K=int(poisson.isf(tail,years*nu));p=delta(len(mats),len(mats[0]));out=[a.copy() for a in p];w=np.exp(-years*nu);out[0]*=w;peak=0;residual=0.
    for k in range(1,K+1):
        acc=None
        for rate,group in events:
            if not rate:continue
            b=list(p)
            for i in group:b[i]=np.einsum('air,ij->ajr',p[i],mats[i])
            if acc is None:acc=[a.copy() for a in b];acc[0]*=rate/nu
            else:
                acc=add(acc,b,1,rate/nu);peak=max(peak,sum(a.size for a in acc));acc,err=rounding(acc,rank);residual+=err
        p=acc;w*=years*nu/k;out=add(out,p,1,w);peak=max(peak,sum(a.size for a in out));out,err=rounding(out,rank);residual+=err
    before=mass(out);out[0]/=before
    return out,{'stored_coefficients':sum(a.size for a in out),'max_intermediate_tt_coefficients':peak,'normalization_before':before,'rounding_local_residual_sum':residual}

def candidate(n,topology,rank,optimized=True):
    e,ev,r,rv=inputs(n,topology=topology);fn=propagate_streaming if optimized else propagate_tt
    E,ei=fn(e,ev,rank);R,ri=fn(r,rv,rank);v,di=contract_targets(E,R)
    return v,E,R,ei,ri,di

def gate(result,ref):
    v,E,R,ei,ri,di=result;rel=abs(v-ref)/np.maximum(abs(ref),1e-15)
    neg=sum(float(-a[a<0].sum()) for a in [dense(E),dense(R)])
    ok=bool(rel[4]<=.05 and max(rel[:4])<=.01 and neg<=1e-10 and di['histogram_negative_mass']<=1e-10 and abs(di['histogram_mass']-1)<=1e-10)
    return {'pass':ok,'relative_errors':rel.tolist(),'factor_negative_mass':neg,'histogram_negative_mass':di['histogram_negative_mass']}

def adaptive(n,topology,ref):
    """Reference-assisted research rank selection, not a reference-free production guarantee."""
    attempts=[]
    for rank in [4,8,16,32]:
        result=candidate(n,topology,rank);g=gate(result,ref);attempts.append({'rank':rank,**g})
        if g['pass']:return result,attempts
    return result,attempts

def samples(p,q,F,n,seed):
    rng=np.random.default_rng(seed);cdf=np.cumsum(q);cdf[-1]=1;ids=np.searchsorted(cdf,rng.random((n,3)));w=np.prod(p[ids]/q[ids],axis=1)
    return evaluate_paths(ids,F)*w[:,None]

def fit_proposal(p,F,guide,seed=777):
    # Same search budget for tensor-guided and classical proposals. Defensive p mixture.
    scores=[];proposals=[]
    for theta in [1.,2.,4.,8.,12.]:
        tilt=guide*np.exp(theta*F[:,0]/160e6);tilt/=tilt.sum();q=.1*p+.9*tilt
        y=samples(p,q,F,1024,seed+int(theta));scores.append(float(np.mean(y[:,4]**2)));proposals.append(q)
    # Zero-hit pilots are unreliable: don't select a zero empirical second moment.
    valid=[i for i,s in enumerate(scores) if s>0];chosen=min(valid,key=lambda i:scores[i]) if valid else 2
    return proposals[chosen],{'theta':[1,2,4,8,12][chosen],'pilot_paths':5120,'scores':scores,'zero_hit_fallback':not bool(valid)}

def main():
    out={'version':4,'environment':{'python':platform.python_version(),'numpy':np.__version__,'cpu':next(x.split(':')[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name'))},'solver':[],'sampling':[]}
    for n,top in [(2,'global'),(5,'global'),(5,'adjacent'),(8,'global')]:
        e,ev,r,rv=inputs(n,topology=top);ref_fn=(lambda:conditional_targets(e,ev,r,rv)[0]) if top=='global' else (lambda:dense_targets(dense_uniform(e,ev),dense_uniform(r,rv)))
        ts=[]
        for _ in range(10):t=time.perf_counter();ref=ref_fn();ts.append(time.perf_counter()-t)
        t=time.perf_counter();chosen,attempts=adaptive(n,top,ref);selection=time.perf_counter()-t;rank=attempts[-1]['rank']
        row={'countries':n,'topology':top,'classical_median_s':float(np.median(ts)),'rank_selection_including_diagnostics_s':selection,'attempts':attempts,'methods':[]}
        for opt in [False,True]:
            times=[]
            for _ in range(10):t=time.perf_counter();res=candidate(n,top,rank,opt);times.append(time.perf_counter()-t)
            row['methods'].append({'name':'Streaming TT' if opt else 'Original TT','rank':rank,'median_s':float(np.median(times)),'min_s':min(times),'max_s':max(times),'peak_intermediate_coefficients':max(res[3]['max_intermediate_tt_coefficients'],res[4]['max_intermediate_tt_coefficients']),**gate(res,ref)})
        out['solver'].append(row);print('solver',n,top,flush=True)
    t=time.perf_counter();p,term,F=model('adb-base');ref=term@F;shared=time.perf_counter()-t
    e,ev,r,rv=inputs(2);t=time.perf_counter();E,_=propagate_streaming(e,ev,8,years=1);R,_=propagate_streaming(r,rv,8,years=1);guide=np.outer(dense(E),dense(R)).ravel();negative=float(-guide[guide<0].sum());guide=np.maximum(guide,0);guide/=guide.sum();ttsetup=time.perf_counter()-t
    for name,g in [('Tuned classical IS',p),('Tensor-guided IS',guide)]:
        t=time.perf_counter();q,fit=fit_proposal(p,F,g);setup=time.perf_counter()-t+(ttsetup if name.startswith('Tensor') else 0)
        means=[];times=[];ses=[]
        for rep in range(32):
            t=time.perf_counter();y=samples(p,q,F,16384,10000+rep);means.append(y.mean(axis=0));ses.append(y.std(axis=0,ddof=1)/np.sqrt(len(y)));times.append(time.perf_counter()-t)
        means=np.array(means);ses=np.array(ses)
        out['sampling'].append({'method':name,'fit':fit,'shared_model_setup_s':shared,'proposal_setup_s':setup,'estimate_median_s':float(np.median(times)),'one_query_total_s':shared+setup+float(np.median(times)),'total_paths_per_estimate':16384,'replicates':32,'relative_rmse':(np.sqrt(np.mean((means-ref)**2,axis=0))/np.maximum(abs(ref),1e-15)).tolist(),'mean':means.mean(axis=0).tolist(),'reference':ref.tolist(),'normal_interval_coverage_counts':np.sum(abs(means-ref)<=1.96*ses,axis=0).tolist(),'guide_negative_mass_before_proposal_clip':negative if name.startswith('Tensor') else 0})
    out['limitations']=['Sampling guide enumerates the 100-state annual distribution.','Adaptive rank selection uses independent reference and dense factor diagnostics; selection costs are reported separately.','Intermediate coefficient counts are not peak RAM.','No independent peak-memory advantage measurement; process RSS includes all experiments.','Normal confidence coverage is descriptive, not guaranteed for rare events.']
    out['whole_process_peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    Path('dist/data/research-v4.json').write_text(json.dumps(out,indent=2));print(json.dumps(out['sampling'],indent=2))
if __name__=='__main__':main()
