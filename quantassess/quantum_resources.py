"""Transparent macro-level logical resource model, NOT a compiled quantum circuit.
Canonical BHMT AE, reversible fixed-point inverse-CDF sampler, conservative
arithmetic budgets and an ancilla-rich reflection. No physical qubit estimate.
"""
from math import ceil,log2,pi,sqrt
import json
from pathlib import Path
from scipy.stats import binom
ROOT=Path(__file__).resolve().parents[1]

def mcx_toffolis(controls):
 return max(0,2*controls-3) if controls>=2 else 0

def controlled_increment_cost(width,offset=0,extra_controls=1):
 return sum(mcx_toffolis(extra_controls+k-offset) for k in range(offset,width))

def sampler_budget(n,groups,max_degree,p,relative_error=.05,target="threshold"):
 """Macro counts for uniform registers kept coherent, not loaded amplitudes.
 Four shared EQ CDF thresholds, one rain threshold; 4 conditional EQ rows,
 4 thresholds per row, plus a deterministic >=4 shared-count branch.
 Independent conditional severities and the capped-count structure are assumed.
 """
 if n<2 or groups<1 or max_degree<1 or not 0<p<1 or not 0<relative_error<1:raise ValueError('invalid resource inputs')
 eps=relative_error*p;b=ceil(log2(40*(n+groups)/eps));qrandom=2*b*(n+groups)
 h=max(3,ceil(log2(4*max_degree+1)));w=ceil(log2(32*n+1))
 # comparator clean flag <=2(b-1) Toffolis; compute/uncompute is doubled.
 comparator=2*(b-1)
 eq_shared=4*(2*comparator+controlled_increment_cost(3))
 rain_shared=comparator
 # Compute/uncompute incident-count sums, budgeted at maximum degree.
 add3=sum(controlled_increment_cost(h,j) for j in range(3));incident=2*n*max_degree*add3
 eq_local=16*(2*comparator+controlled_increment_cost(3,extra_controls=2))+8*mcx_toffolis(h)+4*(h-1)
 rain_local=2*comparator+mcx_toffolis(max_degree+1) # OR of shared flags plus private rain
 # Fixed base contract: 7*EQ+4*rain. Three input bits x 3 set bits plus rain.
 loss=n*10*controlled_increment_cost(w) if target=="threshold" else 0;mark=2*(w-1) if target=="threshold" else mcx_toffolis(4*n)
 tof=groups*(eq_shared+rain_shared)+n*(eq_local+rain_local)+incident+loss+mark
 work=4*(n+groups)+max(2*b+2*h+3*w+max_degree+16,4*n-2)
 return {'uniform_precision_bits':b,'cdf_total_variation_bound':5*(n+groups)*2.**(-b),'cdf_numerical_bias_budget':eps/8,'absolute_error_budget':eps,'random_register_qubits':qrandom,'oracle_work_qubits_budget':work,'forward_oracle_toffoli_budget':tof,'forward_oracle_t_budget':7*tof,'components_toffoli':{'shared_sampling':groups*(eq_shared+rain_shared),'local_conditional_sampling':n*(eq_local+rain_local),'incident_sums_compute_uncompute':incident,'loss_accumulation':loss,'threshold_marking':mark}}

def estimate(n,groups,max_degree,p,relative_error=.05,target="threshold"):
 a=sampler_budget(n,groups,max_degree,p,relative_error,target);epsq=.75*relative_error*p
 ap=min(.5,p+.25*relative_error*p) if p<.5 else .5
 v=ap*(1-ap);Mreal=pi*(sqrt(v)+sqrt(v+epsq))/epsq;m=ceil(log2(Mreal));M=2**m
 failure=1-8/pi**2;repeats=next(r for r in range(1,101,2) if binom.sf(r//2,r,failure)<=.04)
 D=a['random_register_qubits'];work=a['oracle_work_qubits_budget'];reflection=mcx_toffolis(D)
 # Controlled Grover: U H S0(controlled) H U^-1; U itself need not be controlled.
 tq=2*a['forward_oracle_t_budget']+7*reflection
 # QFT rotations are unsynthesized: explicit configurable-style planning budget.
 rotations=3*m*(m-1)//2;rot_error=.005/max(1,repeats*rotations);per_rotation=ceil(4*log2(1/rot_error)+20)
 total=repeats*((M-1)*tq+a['forward_oracle_t_budget']+rotations*per_rotation)
 logical=D+max(work,D-2)+m+1
 return {'target':target,'countries':n,'shared_groups_per_peril':groups,'max_incident_groups':max_degree,'tail_probability_assumed':p,'relative_error':relative_error,**a,'ae_phase_qubits':m,'ae_M':M,'median_repetitions':repeats,'ae_failure_bound':float(binom.sf(repeats//2,repeats,failure)),'controlled_grover_t_budget':tq,'qft_t_budget_per_repeat':rotations*per_rotation,'logical_qubits_budget':logical,'total_t_budget':total,'optimistic_factory_floor_seconds':{str(F):total/F for F in [1e6,1e8,1e10]},'status':'Analytical macro budget, not compiled or hardware-validated; throughput floors omit depth, Clifford latency, routing and error correction.'}

def classical_cost(p,r,seconds_per_path,variance_reduction=1,relative_variance=None,fit_seconds=0):
 v=(1-p)/(p*variance_reduction) if relative_variance is None else relative_variance
 # Normal/CLT planning approximation; not a finite-sample confidence guarantee.
 N=max(1,ceil(1.959963984540054**2*v/(r*r)))
 return {'relative_variance_assumed':v,'samples_per_peril_or_path':N,'seconds':fit_seconds+N*seconds_per_path}

def run():
 from .frontier_v7 import groups_for
 out={'date':'2026-11-06','status':'Resource estimates only. No quantum circuit synthesis, execution or advantage demonstration.','assumptions':{'relative_error':.05,'ae_confidence_failure_allocation':.04,'synthesis_failure_allocation':.005,'hardware_failure_allocation':.005,'oracle':'fixed-point reversible sampling for base capped independent-severity model; strict portfolio threshold indicator','T_per_Toffoli':7,'rotation_T_model':'ceil(4 log2(1/delta_rotation)+20), engineering budget not synthesized count','hardware_rates':'1e6,1e8,1e10 effective T/s are hypothetical throughput sensitivities, not available hardware claims','classical_confidence':'95% normal approximation, conditional on stated variance; not guaranteed for unknown heavy-tail IS weights'},'resource_rows':[],'crossover_rows':[]}
 for n in [16,32,64,128]:
  g=3*n;degree=min(6,n-1)
  for p in [1e-2,1e-4,1e-6,1e-8,1e-10,1e-12]:out['resource_rows'].append(estimate(n,g,degree,p))
 # Parameterized crossings; p is a sensitivity input, not a model prediction.
 for n in [16,32,64,128]:
  g=3*n;d=min(6,n-1)
  for rho in [1,100,10000]:
   for F in [1e6,1e8,1e10]:
    passing=[]
    for exponent in range(2,31):
     p=10.**(-exponent);q=estimate(n,g,d,p);c=classical_cost(p,.05,1e-6*n/64,variance_reduction=rho)
     if q['total_t_budget']/F<c['seconds']:passing.append(exponent)
    out['crossover_rows'].append({'topology_assumed':'three edge-disjoint random cycles (6-regular)','countries':n,'variance_reduction_assumed':rho,'effective_T_per_second_assumed':F,'classical_seconds_per_path_assumed':1e-6*n/64,'first_passing_p_on_decade_grid':10.**(-passing[0]) if passing else None,'meaning':'First throughput-only candidate crossing on p=1e-2..1e-30 grid; necessary not sufficient, excludes fit and all quantum depth/architecture overhead.'})
 # Bounded-relative-variance regime: rare p does not create a free advantage.
 out['bounded_relative_variance']=[{'countries':64,'p':p,'relative_variance_assumed':v,'classical':classical_cost(p,.05,1e-6,relative_variance=v),'quantum':estimate(64,192,6,p)} for p in [1e-4,1e-8,1e-12] for v in [1,10,100]]
 f=ROOT/'dist'/'importance-v7.json'
 if f.exists():
  out['measured_is_sensitivities']=[]
  for c in json.loads(f.read_text())['cases']:
   n=c['countries'];g=len(groups_for(n,c['topology'],c['overlap']));degree=min(2*c['overlap'],n-1);p=c['probability_estimate'];q=estimate(n,g,degree,p,target="exhaustion");cv=c['conservative_empirical_relative_variance'];cc=classical_cost(p,.05,c['pair_seconds_per_path'],relative_variance=cv,fit_seconds=c['fit_seconds'])
   out['measured_is_sensitivities'].append({'countries':n,'topology':c['topology'],'overlap':c['overlap'],'pilot_precision_gate':c['pilot_precision_gate'],'nominal_relative_95_t_halfwidth':c['nominal_relative_95_t_halfwidth'],'p_estimate':p,'empirical_relative_variance':cv,'fit_seconds':c['fit_seconds'],'classical_planning_seconds':cc['seconds'],'required_T_per_second_throughput_only':q['total_t_budget']/cc['seconds'],'resources':q,'caution':'IS variance and p are empirical pilot estimates, not certified inputs; quantum oracle marks exhaustion; IS integrates private outcomes. No claim that this oracle is the best possible quantum design.'})
 (ROOT/'dist'/'quantum-resources-v7.json').write_text(json.dumps(out,indent=2));print('Resource estimates saved')
if __name__=='__main__':run()
