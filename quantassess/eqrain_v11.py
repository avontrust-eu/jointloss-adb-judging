"""Bounded term-AE, disjoint-range oracle, synthesis and gate-noise audit."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
from pathlib import Path
import argparse,json,time,platform,hashlib
import numpy as np
from qiskit import QuantumCircuit,transpile,qasm3
from qiskit.circuit.library import StatePreparation
from qiskit.quantum_info import Statevector,Operator
from qiskit.transpiler.passes import SolovayKitaev
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel,depolarizing_error
from .benchmark import model,SCENARIOS
from .eqrain_rebuild import oracle as old_oracle,amplification
from .quantum_candidate import likelihood_fit,conservative_intervals,resources
ROOT=Path(__file__).resolve().parents[1];SEED=20261108;POWERS=[0,1,2,4,8,16]
TARGETS={1:'joint_attachment',2:'loss_above_80m',4:'both_exhausted'}

def blocks(good):
 """Disjoint aligned power-of-two ranges; never include padding."""
 g=np.asarray(good,bool)
 if g.shape!=(100,):raise ValueError('100 labels required')
 out=[];i=0
 while i<100:
  if not g[i]:i+=1;continue
  size=1
  while i%(2*size)==0 and i+2*size<=100 and np.all(g[i:i+2*size]):size*=2
  out.append((i,size));i+=size
 return out

def flag(good):
 c=QuantumCircuit(8,name='range_flag')
 for start,size in blocks(good):
  controls=list(range(size.bit_length()-1,7));zeros=[q for q in controls if not (start>>q)&1]
  for q in zeros:c.x(q)
  c.mcx(controls,7)
  for q in zeros:c.x(q)
 return c

def prepare(p,good):
 p=np.asarray(p,float)
 if p.shape!=(100,) or min(p)<0 or abs(p.sum()-1)>1e-12:raise ValueError('invalid law')
 c=QuantumCircuit(8,name='A_ranges');c.append(StatePreparation(np.sqrt(np.pad(p,(0,28)))),range(7));c.compose(flag(good),inplace=True);return c

def compile_c(c):return transpile(c,basis_gates=['u','cx'],optimization_level=1,seed_transpiler=SEED)
def save(out,name,d):
 out.mkdir(parents=True,exist_ok=True);(out/name).write_text(json.dumps(d,indent=2)+'\n')
def base():return {'seed':SEED,'python':platform.python_version(),'qiskit':__import__('qiskit').__version__,'claim':'No quantum advantage; direct term preparation from classical exact law.'}

def term(out,shots=2048,repeats=32):
 d=base();d.update({'stage':'term','shots_per_power':shots,'repeats':repeats,'powers':POWERS,'cases':[],'failures':[],'sampling':'Seeded binomial draws from simulated ideal circuit state probabilities; not hardware shots or gate-runtime evidence.'})
 for si,s in enumerate(SCENARIOS):
  _,p,F=model(s)
  for target,label in TARGETS.items():
   good=F[:,target]>0;A=prepare(p,good);psi=Statevector.from_instruction(A).data;exact=float(p@good)
   U=Operator(flag(good)).data;truth=max(abs(abs(U[i+128*(b^int(i<100 and good[i])),i+128*b])-1) for i in range(128) for b in [0,1])
   sv=psi.copy();probs=[];curve=[]
   for k in range(max(POWERS)+1):
    if k in POWERS:
     observed=float(np.sum(abs(sv[128:])**2));pred=float(np.sin((2*k+1)*np.arcsin(np.sqrt(exact)))**2);probs.append(observed);curve.append(abs(observed-pred))
    marked=sv.copy();marked[128:]*=-1;sv=2*psi*np.vdot(psi,marked)-marked
   # Independent Qiskit Grover implementation at k=1.
   qiskit_p=float(Statevector.from_instruction(amplification(A,1)).probabilities([7])[1]);grover_error=abs(qiskit_p-probs[1])
   runs=[]
   for rep in range(repeats):
    seed=SEED+10000*si+100*target+rep;rng=np.random.default_rng(seed);hits=rng.binomial(shots,np.clip(probs,0,1));fit=likelihood_fit(hits,shots,POWERS);fit.update({'seed':seed,'counts':[{'0':int(shots-h),'1':int(h)} for h in hits],'conservative_95_intervals':conservative_intervals(hits,shots,POWERS)});runs.append(fit)
   estimates=np.array([r['estimate'] for r in runs]);widths=[sum(hi-lo for lo,hi in r['conservative_95_intervals']) for r in runs]
   rec={'scenario':s,'target':label,'exact':exact,'prepared':float(np.sum(abs(psi[128:])**2)),'truth_error':float(truth),'max_curve_error':max(curve),'independent_grover_error':grover_error,'blocks':blocks(good),'resources':resources(compile_c(A)),'A_inverse_calls_per_repeat':shots*sum(2*k+1 for k in POWERS),'rmse':float(np.sqrt(np.mean((estimates-exact)**2))),'relative_rmse':float(np.sqrt(np.mean((estimates-exact)**2))/exact),'max_relative_error':float(max(abs(estimates-exact))/exact),'conservative_coverage':sum(any(lo<=exact<=hi for lo,hi in r['conservative_95_intervals']) for r in runs),'lr_coverage':sum(any(lo<=exact<=hi for lo,hi in r['nominal_lr95_intervals']) for r in runs),'median_interval_union_width':float(np.median(widths)),'median_relative_interval_union_width':float(np.median(widths)/exact),'runs':runs}
   d['cases'].append(rec)
   if max(truth,max(curve),grover_error)>1e-10:d['failures'].append({'scenario':s,'target':label,'reason':'circuit parity'})
   save(out,'eqrain-term-v11.json',d);print(s,label,rec['relative_rmse'],flush=True)
 d['gate']='PASS_CIRCUIT_PARITY' if not d['failures'] else 'FAIL';save(out,'eqrain-term-v11.json',d)

def synthesis(out,degree=5):
 d=base();d.update({'stage':'synthesis','recursion_degree':degree,'basic_approximation_depth':12,'rotation_basis':'U/CX before Clifford+T synthesis','records':[],'acceptance':{'distribution_total_variation':.001,'event_relative_bias':.01}})
 _,p,F=model('adb-base');good=F[:,1]>0;new=prepare(p,good);old=QuantumCircuit(8);old.append(StatePreparation(np.sqrt(np.pad(p,(0,28)))),range(7));old.compose(old_oracle(good,'complement_guarded'),inplace=True)
 d['comparison']={'old_guarded':resources(compile_c(old)),'range_guarded':resources(compile_c(new))};save(out,'synthesis-v11.json',d)
 c=compile_c(new);t=time.perf_counter();syn=SolovayKitaev(recursion_degree=degree,depth=12)(c);actual=Statevector.from_instruction(syn).probabilities();ref=Statevector.from_instruction(new).probabilities();data=actual[:128]+actual[128:];events=[]
 for target,label in TARGETS.items():
  value=float(data[:100]@F[:,target]);truth=float(p@F[:,target]);events.append({'target':label,'ideal':truth,'synthesized':value,'absolute_bias':abs(value-truth),'relative_bias':abs(value-truth)/truth})
 # Check the objective flag separately; distribution events alone do not test the oracle.
 flagp=float(actual[128:].sum());tv=float(abs(actual-ref).sum()/2)
 d['records'].append({'resources':resources(syn),'seconds':time.perf_counter()-t,'full_8qubit_distribution_tv':tv,'flag_probability':flagp,'flag_absolute_bias':abs(flagp-float(p@good)),'flag_relative_bias':abs(flagp-float(p@good))/float(p@good),'data_event_bias':events,'padded_mass':float(sum(data[100:])),'pass':bool(tv<=.001 and max(e['relative_bias'] for e in events)<=.01 and abs(flagp-float(p@good))/float(p@good)<=.01)})
 circuit_dir=out/'circuits';circuit_dir.mkdir(parents=True,exist_ok=True)
 (circuit_dir/'eqrain-term-A-v11.qasm').write_text(qasm3.dumps(new));d['gate']='PASS_BIAS_BUDGET' if d['records'][-1]['pass'] else 'FAIL_BIAS_BUDGET';save(out,'synthesis-v11.json',d)

def noise(out):
 d=base();d.update({'stage':'noise','method':'CPU density_matrix exact channel propagation; no finite-shot sampling','channel':'Qiskit depolarizing_error(p,1) after every u; depolarizing_error(p,2) after every cx; no readout noise','rates':[0,1e-5,1e-4,1e-3],'records':[],'hardware_claim':'No hardware calibration or physical mapping. Same p for one- and two-qubit channels is a sensitivity assumption.'})
 _,p,F=model('adb-base');A=compile_c(prepare(p,F[:,1]>0));d['resources']=resources(A);ideal=float(p@F[:,1]);sim=AerSimulator(method='density_matrix',max_parallel_threads=1)
 for rate in d['rates']:
  nm=NoiseModel()
  if rate:nm.add_all_qubit_quantum_error(depolarizing_error(rate,1),['u']);nm.add_all_qubit_quantum_error(depolarizing_error(rate,2),['cx'])
  c=A.copy();c.save_probabilities();t=time.perf_counter();v=np.asarray(sim.run(c,noise_model=nm,shots=1,seed_simulator=SEED).result().data(0)['probabilities']);observed=float(sum(v[128:]));padding=float(sum(v[i]+v[i+128] for i in range(100,128)))
  d['records'].append({'p':rate,'ideal':ideal,'full_gate_probability':observed,'relative_bias':abs(observed-ideal)/ideal,'padded_mass':padding,'output_flag_probe_probability':(1-rate)*ideal+rate/2,'seconds':time.perf_counter()-t,'within_5pct_bias':abs(observed-ideal)/ideal<=.05});save(out,'noise-v11.json',d);print('noise',rate,observed,flush=True)
 d['largest_tested_p_within_5pct_bias']=max(r['p'] for r in d['records'] if r['within_5pct_bias']);d['gate']='SENSITIVITY_ONLY_NO_CLASSICAL_COMPARISON';save(out,'noise-v11.json',d)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--stage',choices=['term','synthesis','noise'],required=True);a.add_argument('--out',default=str(ROOT/'dist'));a.add_argument('--degree',type=int,default=5);v=a.parse_args();out=Path(v.out)
 try:
  if v.stage=='synthesis':synthesis(out,v.degree)
  else:globals()[v.stage](out)
 except Exception as e:save(out,'failure-'+v.stage+'.json',dict(base(),error=repr(e)));raise
