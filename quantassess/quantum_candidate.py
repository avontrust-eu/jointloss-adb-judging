"""Executable 3-qubit rain-component amplitude estimation; no speedup claim."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import argparse,json,time,platform,hashlib
from . import platform_resources as resource
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import chi2,beta
from qiskit import QuantumCircuit,transpile,qasm3
from qiskit.circuit.library import grover_operator
from qiskit.quantum_info import Statevector,Operator
from qiskit.transpiler.passes import SolovayKitaev
from qiskit_aer import AerSimulator
import qiskit,qiskit_aer
ROOT=Path(__file__).resolve().parents[1]
POWERS=[0,1,2,4,8,16];SHOTS=2048;REPEATS=32;SEED=20261107

def rain_law(mu=None,common=None,years=3.):
 mu=-np.log(.98) if mu is None else float(mu);common=.25*mu if common is None else float(common)
 if not 0<=common<=mu or mu<=0 or years<=0:raise ValueError('invalid rate or horizon')
 p00=np.exp(-years*(2*mu-common));one=np.exp(-years*mu)-p00
 return np.array([p00,one,one,1-p00-2*one])

def preparation(p):
 """Input is joint outcome law [00,01,10,11], never the target amplitude."""
 p=np.asarray(p,float)
 if p.shape!=(4,) or np.min(p)<0 or abs(p.sum()-1)>1e-12:raise ValueError('normalized nonnegative four-state law required')
 A=QuantumCircuit(3,name='A');r1=p[2]+p[3]
 A.ry(2*np.arcsin(np.sqrt(r1)),0)
 for value,conditional in [(0,p[1]/(p[0]+p[1])),(1,p[3]/(p[2]+p[3]))]:
  if value==0:A.x(0)
  A.cry(2*np.arcsin(np.sqrt(conditional)),0,1)
  if value==0:A.x(0)
 A.ccx(0,1,2) # joint payout > USD10m for two USD10m rain caps
 return A

def grover(A):
 phase=QuantumCircuit(3);phase.z(2)
 return grover_operator(phase,state_preparation=A)

def circuit(A,k):
 c=QuantumCircuit(3);c.compose(A,inplace=True);Q=grover(A)
 for _ in range(k):c.compose(Q,inplace=True)
 return c

def flag_probability(c):return float(Statevector.from_instruction(c).probabilities([2])[1])
def resources(c):
 return {'qubits':c.num_qubits,'classical_bits':c.num_clbits,'depth':c.depth(),'size':c.size(),'gates':dict(c.count_ops()),'two_qubit_gates':sum(1 for x in c.data if len(x.qubits)==2),'t_count':None if any(name not in ['h','t','tdg','s','sdg','cx','x','y','z','id','barrier','measure'] for name in c.count_ops()) else int(c.count_ops().get('t',0)+c.count_ops().get('tdg',0))}

def likelihood_fit(success,shots,powers=POWERS):
 """Estimator sees counts, shot budgets and powers only; no reference p."""
 grid=np.linspace(0,np.pi/2,32769);success=np.array(success);shots=np.broadcast_to(shots,success.shape)
 def logl(theta):
  a=np.clip(np.sin(np.outer(np.atleast_1d(theta),2*np.array(powers)+1))**2,1e-15,1-1e-15)
  return np.sum(success*np.log(a)+(shots-success)*np.log1p(-a),axis=1)
 ll=logl(grid);j=int(np.argmax(ll));lo=grid[max(0,j-1)];hi=grid[min(len(grid)-1,j+1)];fit=minimize_scalar(lambda t:-float(logl(t)[0]),bounds=(lo,hi),method='bounded',options={'xatol':1e-14});theta=fit.x
 accept=ll>=-fit.fun-chi2.ppf(.95,1)/2;ids=np.flatnonzero(accept);groups=np.split(ids,np.flatnonzero(np.diff(ids)>1)+1)
 intervals=[[float(np.sin(grid[g[0]])**2),float(np.sin(grid[g[-1]])**2)] for g in groups if len(g)]
 return {'estimate':float(np.sin(theta)**2),'nominal_lr95_intervals':intervals,'interval_status':'Asymptotic likelihood-ratio intervals on theta grid; not a finite-sample coverage guarantee.'}

def conservative_intervals(success,shots,powers=POWERS,alpha=.05):
 """Invert simultaneous Bonferroni Clopper-Pearson binomial intervals.
 Finite-sample coverage under independent ideal Bernoulli shots within each k.
 """
 intervals=[(0.,np.pi/2)];tail=alpha/(2*len(powers))
 for h,k in zip(success,powers):
  lo=0. if h==0 else beta.ppf(tail,h,shots-h+1)
  hi=1. if h==shots else beta.ppf(1-tail,h+1,shots-h)
  a=np.arcsin(np.sqrt(lo));b=np.arcsin(np.sqrt(hi));m=2*k+1;allowed=[]
  for j in range(m//2+1):
   for left,right in [(j*np.pi+a,j*np.pi+b),(j*np.pi+np.pi-b,j*np.pi+np.pi-a)]:
    for L,U in intervals:
     lower=max(L,left/m,0.);upper=min(U,right/m,np.pi/2)
     if lower<=upper:allowed.append((max(0.,lower-1e-14),min(np.pi/2,upper+1e-14)))
  intervals=allowed
 return [[float(np.sin(a)**2),float(np.sin(b)**2)] for a,b in intervals]

def synthesize(A,degree=3):
 base=transpile(A,basis_gates=['u','cx'],optimization_level=1,seed_transpiler=SEED)
 return SolovayKitaev(recursion_degree=degree,depth=10)(base)

def run(out=None):
 out=ROOT/'dist' if out is None else Path(out);out.mkdir(exist_ok=True,parents=True);p=rain_law();A=preparation(p);exact=float(p[3]);t=time.perf_counter()
 circuit_dir=out/'circuits';circuit_dir.mkdir(parents=True,exist_ok=True)
 simulator=AerSimulator(method='statevector',device='CPU',max_parallel_threads=1)
 logical=[circuit(A,k) for k in POWERS];compiled=[transpile(c,basis_gates=['u','cx'],optimization_level=1,seed_transpiler=SEED) for c in logical]
 compile_s=time.perf_counter()-t
 measured=[]
 for c in compiled:
  m=c.copy();m.add_register(__import__('qiskit').ClassicalRegister(1,'flag'));m.measure(2,0);measured.append(m)
 checks=[]
 for k,c in zip(POWERS,compiled):
  expected=float(np.sin((2*k+1)*np.arcsin(np.sqrt(exact)))**2);actual=flag_probability(c)
  checks.append({'power':k,'expected':expected,'statevector_probability':actual,'absolute_error':abs(actual-expected),'resources':resources(c)})
 runs=[];Aeval=SHOTS*sum(2*k+1 for k in POWERS)
 for rep in range(REPEATS):
  t=time.perf_counter();result=simulator.run(measured,shots=SHOTS,seed_simulator=SEED+rep).result();sim_s=time.perf_counter()-t
  counts=[result.get_counts(i) for i in range(len(POWERS))];success=[int(c.get('1',0)) for c in counts]
  t=time.perf_counter();estimate=likelihood_fit(success,SHOTS);post_s=time.perf_counter()-t
  mc=int(np.random.default_rng(SEED+1000+rep).binomial(Aeval,exact))/Aeval
  runs.append({'seed':SEED+rep,'success_counts':success,'counts':counts,**estimate,'simulator_seconds':sim_s,'classical_postprocess_seconds':post_s,'classical_mc_estimate_equal_A_calls':mc,'relative_error':abs(estimate['estimate']-exact)/exact,'conservative_95_intervals':conservative_intervals(success,SHOTS)})
 # Actual discrete-basis synthesis is measured separately from the ideal shot run.
 synth=[]
 for degree in [2,3]:
  t=time.perf_counter();S=synthesize(A,degree);seconds=time.perf_counter()-t
  pb=flag_probability(S);deep=circuit(S,max(POWERS));C=transpile(deep,basis_gates=['h','t','tdg','s','sdg','x','z','cx'],optimization_level=0,seed_transpiler=SEED)
  theta=np.arcsin(np.sqrt(pb));actual=flag_probability(C);curve=float(np.sin((2*max(POWERS)+1)*theta)**2)
  synth.append({'recursion_degree':degree,'synthesis_seconds_A':seconds,'prepared_probability':pb,'relative_model_probability_bias':abs(pb-exact)/exact,'A_resources':resources(S),'largest_power_resources':resources(C),'largest_power_probability':actual,'grover_curve_absolute_error_vs_synthesized_law':abs(actual-curve),'interpretation':'Actual Clifford+T circuit counts; approximation bias is measured. These circuits were statevector checked, not used for the ideal-shot results.'})
  (circuit_dir/f'quantum-A-sk{degree}.qasm').write_text(qasm3.dumps(S));None # Large repeated-power circuit is reconstructible from source and A QASM.
 for degree in [4,5]:
  t=time.perf_counter();S=synthesize(A,degree);seconds=time.perf_counter()-t;pb=flag_probability(S)
  synth.append({'recursion_degree':degree,'synthesis_seconds_A':seconds,'prepared_probability':pb,'relative_model_probability_bias':abs(pb-exact)/exact,'A_resources':resources(S),'largest_power_t_count_unoptimized_composition':33*resources(S)['t_count']+16*7,'interpretation':'A is compiled and statevector checked. The k=16 T count follows unoptimized 33 A/inverse-A blocks plus 16 exact 7-T reflections; no scheduled depth claim.'})
  if degree==5:(circuit_dir/'quantum-A-sk5.qasm').write_text(qasm3.dumps(S))
 (circuit_dir/'quantum-A.qasm').write_text(qasm3.dumps(A));(circuit_dir/'quantum-k16.qasm').write_text(qasm3.dumps(compiled[-1]));(circuit_dir/'quantum-A.txt').write_text(str(A.draw(output='text')))
 estimates=np.array([r['estimate'] for r in runs]);mc=np.array([r['classical_mc_estimate_equal_A_calls'] for r in runs]);coverage=sum(any(lo<=exact<=hi for lo,hi in r['nominal_lr95_intervals']) for r in runs)
 from .benchmark import model
 _,term,F=model('adb-base');reference_rain=term.reshape(25,4).sum(axis=0)
 d={'revision':8,'experiment':'Two-country precipitation-only joint-trigger probability','scope':'Three-qubit component proof of concept, not the full EQ+rain benchmark. Noise-free CPU simulation; no hardware or speed advantage claim.','software':{'python':platform.python_version(),'qiskit':qiskit.__version__,'qiskit_aer':qiskit_aer.__version__,'numpy':np.__version__},'law':p.tolist(),'exact_probability':exact,'existing_classical_reference':float(reference_rain[3]),'independent_formula_probability':float(1-2*np.exp(3*np.log(.98))+np.exp(3*1.75*np.log(.98))),'state_preparation_probability':flag_probability(A),'powers':POWERS,'shots_per_power':SHOTS,'replicates':REPEATS,'shots_per_replicate':SHOTS*len(POWERS),'A_or_inverse_A_calls_per_replicate':Aeval,'compile_seconds_U_CX':compile_s,'compiled_A_resources':resources(transpile(A,basis_gates=['u','cx'],optimization_level=1,seed_transpiler=SEED)),'amplification_checks':checks,'synthesis':synth,'runs':runs,'summary':{'quantum_mle_rmse':float(np.sqrt(np.mean((estimates-exact)**2))),'quantum_mle_max_relative_error':float(max(abs(estimates-exact))/exact),'mc_rmse_equal_A_calls':float(np.sqrt(np.mean((mc-exact)**2))),'nominal_lr95_reference_coverage':f'{coverage}/{REPEATS}','conservative95_reference_coverage':f'{sum(any(lo<=exact<=hi for lo,hi in r["conservative_95_intervals"]) for r in runs)}/{REPEATS}','median_simulator_seconds':float(np.median([r['simulator_seconds'] for r in runs])),'median_postprocessing_seconds':float(np.median([r['classical_postprocess_seconds'] for r in runs]))},'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'limitations':['Only the precipitation component and joint trigger event are implemented.','State preparation uses a classically calculated four-state joint law; its scaling is not solved.','MLE LR intervals are asymptotic; repeated-trial coverage is descriptive.','U/CX and Clifford+T counts are compiler outputs without physical mapping or error correction.','A-call equality is not equality of runtime or elementary-gate cost.','Ideal simulation omits device noise; simulator speed is not quantum speed.']}
 (out/'quantum-candidate-v8.json').write_text(json.dumps(d,indent=2));print(json.dumps(d['summary'],indent=2));print('Saved executable circuit experiment')
if __name__=='__main__':run()
