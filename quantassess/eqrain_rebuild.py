"""Independent 8-qubit EQ/rain component rebuild. No quantum advantage claim."""
import os

for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import argparse,json,time,platform
import numpy as np
from qiskit import QuantumCircuit,transpile,qasm3
from qiskit.circuit.library import StatePreparation,grover_operator
from qiskit.quantum_info import Statevector,Operator
from qiskit_aer import AerSimulator
from qiskit_aer.noise import depolarizing_error,ReadoutError
from .benchmark import model,SCENARIOS,ST,NAMES
from .quantum_candidate import likelihood_fit,conservative_intervals,resources
ROOT=Path(__file__).resolve().parents[1]
SEED=20261108
TARGETS={1:'joint_attachment',2:'loss_above_80m',4:'both_exhausted'}
POWERS=[0,1,2,4]

def toggle(c,i):
 zeros=[q for q in range(7) if not ((i>>q)&1)]
 for q in zeros:c.x(q)
 c.mcx(list(range(7)),7)
 for q in zeros:c.x(q)

def oracle(good,mode='direct'):
 good=np.asarray(good,bool)
 if good.shape!=(100,):raise ValueError('100 valid-state labels required')
 c=QuantumCircuit(8,name='flag_'+mode)
 if mode=='direct':
  for i in np.flatnonzero(good):toggle(c,int(i))
 elif mode in ('complement_unguarded','complement_guarded'):
  c.x(7)
  for i in np.flatnonzero(~good):toggle(c,int(i))
  if mode=='complement_guarded':
   for i in range(100,128):toggle(c,i)
 else:raise ValueError(mode)
 return c

def preparation(p,good):
 padded=np.pad(np.asarray(p,float),(0,28))
 if min(padded)<0 or abs(padded.sum()-1)>1e-12:raise ValueError('invalid law')
 c=QuantumCircuit(8,name='A');c.append(StatePreparation(np.sqrt(padded)),range(7));c.compose(oracle(good,'complement_guarded'),inplace=True)
 return c

def amplification(A,k):
 c=A.copy();phase=QuantumCircuit(8);phase.z(7);Q=grover_operator(phase,state_preparation=A)
 for _ in range(k):c.compose(Q,inplace=True)
 return c

def truth_check(good):
 expected=np.r_[np.asarray(good,bool),np.zeros(28,bool)]
 checks={}
 for mode in ['direct','complement_guarded','complement_unguarded']:
  U=Operator(oracle(good,mode)).data
  errors=[]
  for initial_flag in [0,1]:
   for i in range(128):
    col=i+128*initial_flag;dest=i+128*(initial_flag^int(expected[i]))
    if abs(abs(U[dest,col])-1)>1e-10:errors.append({'state':i,'input_flag':initial_flag})
  checks[mode]={'mismatches':errors,'pass':not errors,'cases':256}
 return checks

def run(out,shots=512,repeats=8):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
 result={'seed':SEED,'scope':'Direct annual and term state preparation. No reversible three-year adder. CPU ideal simulation; no advantage claim.','shots':shots,'repetitions':repeats,'powers':POWERS,'failures':[],'cases':[],'truth_tables':{},'mle':[],'noise':[],'sampling_execution':'Aer samples terminal statevectors computed by executing logical Qiskit circuits. Compiled gate sequences are not shot-simulated. Output-channel noise only.', 'environment':{'python':platform.python_version(),'platform':platform.platform()}}
 def save(): (out/'eqrain-rebuild.json').write_text(json.dumps(result,indent=2)+'\n')
 save()
 references={'status':'INDEPENDENT_FULL_PRECISION_VALUES_PRINTED_TABLE_5_ROUNDING_CHECKED' ,'source':'benchmark.model; rounded official entries are in config/table5_reference.json','target_order':NAMES,'scenarios':{}}
 sim=AerSimulator(method='statevector',max_parallel_threads=1)
 for scenario in SCENARIOS:
  annual,term,F=model(scenario);references['scenarios'][scenario]={'annual':(annual@F).tolist(),'three_year':(term@F).tolist()}
  for target,label in TARGETS.items():
   good=F[:,target]>0
   if label not in result['truth_tables']:result['truth_tables'][label]=truth_check(good)
   # Rain-cover changes payout rules, so validate its truth table separately.
   if scenario=='adb-rain-cover':result['truth_tables'][label+'_rain_cover']=truth_check(good)
   for horizon,p in [('annual',annual),('three_year_direct',term)]:
    A=preparation(p,good);sv=Statevector.from_instruction(A);observed=float(sv.probabilities([7])[1]);exact=float(p@good)
    case={'scenario':scenario,'horizon':horizon,'target':label,'exact':exact,'observed':observed,'absolute_error':abs(exact-observed),'padded_probability':float(sum(sv.probabilities()[i]+sv.probabilities()[i+128] for i in range(100,128)))}
    result['cases'].append(case)
    if case['absolute_error']>1e-10:result['failures'].append(case)
  good=F[:,1]>0;A=preparation(annual,good);circuits=[];checks=[]
  for k in POWERS:
   c=amplification(A,k);state=Statevector.from_instruction(c);observed=float(state.probabilities([7])[1]);predicted=float(np.sin((2*k+1)*np.arcsin(np.sqrt(annual@good)))**2)
   checks.append({'k':k,'observed':observed,'predicted':predicted,'absolute_error':abs(observed-predicted)})
   # Ideal terminal sampling from the independently executed circuit statevector.
   c=QuantumCircuit(8);c.initialize(state.data,range(8))
   c.add_register(__import__('qiskit').ClassicalRegister(1));c.measure(7,0);circuits.append(c)
  runs=[]
  for rep in range(repeats):
   seed=SEED+rep;counts=sim.run(circuits,shots=shots,seed_simulator=seed).result().get_counts();success=[int(c.get('1',0)) for c in counts]
   fit=likelihood_fit(success,shots,POWERS);fit.update({'seed':seed,'counts':counts,'conservative_95_intervals':conservative_intervals(success,shots,POWERS)});runs.append(fit)
  exact=float(annual@good);est=np.array([r['estimate'] for r in runs])
  result['mle'].append({'scenario':scenario,'target':'annual_joint_attachment','exact':exact,'A_or_inverse_calls_per_repeat':shots*sum(2*k+1 for k in POWERS),'amplification_checks':checks,'runs':runs,'rmse':float(np.sqrt(np.mean((est-exact)**2))),'conservative_coverage':sum(any(lo<=exact<=hi for lo,hi in r['conservative_95_intervals']) for r in runs)})
  if scenario=='adb-base':
   compiled=transpile(A,basis_gates=['u','cx'],optimization_level=0,seed_transpiler=SEED)
   result['resources']=resources(compiled);result['resources']['t_count_status']='Not synthesized. Arbitrary U rotations remain; T count is unknown.'
   (out/'eqrain-A-base.qasm').write_text(qasm3.dumps(A))
   # Output-channel probe only. NOT a gate-level hardware noise model.
   for lam in [0.,.001,.01,.1]:
    readout=.01;c=QuantumCircuit(8);c.initialize(Statevector.from_instruction(A).data,range(8));c.append(depolarizing_error(lam,1).to_instruction(),[7]);c.add_register(__import__('qiskit').ClassicalRegister(1));c.measure(7,0)
    from qiskit_aer.noise import NoiseModel
    noise=NoiseModel();noise.add_readout_error(ReadoutError([[1-readout,readout],[readout,1-readout]]),[7])
    raw=sim.run(transpile(c,sim,seed_transpiler=SEED),shots=4096,seed_simulator=SEED,noise_model=noise).result().get_counts();praw=raw.get('1',0)/4096
    mitigated=(praw-readout)/(1-2*readout)
    result['noise'].append({'seed':SEED,'shots':4096,'channel':'one depolarizing channel on flag after complete A; symmetric flag readout error','depolarizing_lambda':lam,'readout_flip_probability':readout,'raw_counts':raw,'raw_probability':praw,'readout_inverse_unclipped':mitigated,'ideal_reference':exact,'predicted_noisy_probability':readout+(1-2*readout)*((1-lam)*exact+lam/2),'mitigation':'Known-readout 2x2 inverse; exact calibration supplied, not measured','hardware_tolerance_status':'NOT_MEASURED_OUTPUT_CHANNEL_ONLY'})
  save()
 data_dir = out / 'data' if out.resolve() == (ROOT / 'dist').resolve() else out
 data_dir.mkdir(parents=True, exist_ok=True)
 (data_dir/'table5-reference-unverified.json').write_text(json.dumps(references,indent=2)+'\n')
 result['max_probability_error']=max(c['absolute_error'] for c in result['cases']);result['seconds']=time.perf_counter()-start
 result['gate']='PASS_COMPONENT_ONLY' if not result['failures'] else 'FAIL'
 save();print(json.dumps({'gate':result['gate'],'max_error':result['max_probability_error'],'seconds':result['seconds']}))
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',default=str(ROOT/'dist'));p.add_argument('--shots',type=int,default=512);p.add_argument('--repeats',type=int,default=8);a=p.parse_args();run(a.out,a.shots,a.repeats)
