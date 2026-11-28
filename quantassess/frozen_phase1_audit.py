"""Audit saved Phase 1 evidence. No random draws, synthesis or new experiments."""
import argparse, ast, hashlib, json, math, sys, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'dist/phase1-frozen-input.zip'

def close(actual, expected):
    return math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-15)

def costs(powers, shots, a_cost, reflection_cost):
    if len(powers) != len(shots) or any(k < 0 for k in powers) or any(n < 0 for n in shots):
        raise ValueError('Invalid schedule')
    return sum(n * ((2*k+1)*a_cost + k*reflection_cost) for k,n in zip(powers,shots))

def audit(archive=ARCHIVE):
    failures=[]
    with zipfile.ZipFile(archive) as z:
        files={n.split('/',1)[1]:z.read(n) for n in z.namelist() if not n.endswith('/')}
    hashes=json.loads(files['source-code/HASHES.json'])
    for name,expected in hashes.items():
        name=name.replace('\\','/').split('/',1)[1]
        if name not in files or hashlib.sha256(files[name]).hexdigest()!=expected:
            failures.append('Hash mismatch: '+name)
    d=json.loads(files['raw-results/end_to_end_costs.json'])
    external={Path(n).stem for n in files if n.startswith('source-code/') and n.endswith('.py')}
    local={p.stem for p in ROOT.glob('*.py')}
    known=external|local|sys.stdlib_module_names|{'numpy','scipy','qiskit','qiskit_aer','psutil','matplotlib','torch'}
    missing={}
    for name,data in files.items():
        if not name.startswith('source-code/') or not name.endswith('.py'):continue
        for node in ast.walk(ast.parse(data.decode('utf-8-sig'))):
            names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module or ''] if isinstance(node,ast.ImportFrom) else []
            for module in names:
                module=module.split('.')[0]
                if module and module not in known:missing.setdefault(module,set()).add(name)
    original_missing = {k:sorted(v) for k,v in sorted(missing.items())}
    recovery = None
    if (ROOT / 'dist/phase1-source-recovery.zip').exists():
        from .phase1_source_recovery import source_inventory
        recovery = source_inventory()
        if recovery['failures']:
            failures.extend(recovery['failures'])
        elif recovery['source_gate'] == 'COMPLETE_RECOVERED':
            missing = {}
    cases={}
    for name,res in [('joint_attachment','joint'),('both_exhausted','exhaustion')]:
        c=d['fresh_32rep'][name];r=d['resources'][res];truth=d['exact'][name];runs=c['runs']
        if len(runs)!=c['replicates'] or len({v['seed'] for v in runs})!=len(runs):failures.append(name+': replicate/seed mismatch')
        rmse=math.sqrt(sum((v['estimate']-truth)**2 for v in runs)/len(runs))
        if not close(rmse,c['mle_rmse']):failures.append(name+': RMSE mismatch')
        coverage={}
        for field,flag,label,summary in [('nominal_lr95_intervals','nominal_lr95_covers_exact','LR','nominal_lr95_coverage'),('conservative_95_intervals','conservative_95_covers_exact','conservative','conservative95_coverage')]:
            count=0
            for run in runs:
                intervals=run[field]
                if any(not 0<=lo<=hi<=1 for lo,hi in intervals):failures.append(name+': invalid interval')
                covered=any(lo<=truth<=hi for lo,hi in intervals);count+=covered
                if covered!=run[flag]:failures.append(name+': coverage flag mismatch')
            coverage[label]=f'{count}/{len(runs)}'
            if coverage[label]!=c[summary]:failures.append(name+': coverage total mismatch')
        for run in runs:
            counts=run['success_counts']
            if len(counts)!=len(c['shots_per_power']) or any(not isinstance(x,int) or not 0<=x<=n for x,n in zip(counts,c['shots_per_power'])):failures.append(name+': invalid raw counts')
        calls=costs(c['powers'],c['shots_per_power'],1,0)
        t=costs(c['powers'],c['shots_per_power'],r['A_T'],r['reflection_T'])
        cx=costs(c['powers'],c['shots_per_power'],r['A_CX'],r['reflection_CX'])
        for key,value in [('A_calls_per_replicate',calls),('total_T_per_replicate',t),('total_CX_per_replicate',cx),('total_T_32rep',t*len(runs)),('total_CX_32rep',cx*len(runs)),('floor_seconds_at_1e8_T_per_s_per_replicate',t/1e8)]:
            if not close(c[key],value):failures.append(name+': cost mismatch '+key)
        exact_seconds=d['end_to_end_accounting']['input_construction']['exact_end_to_end_measured_median_seconds']
        cases[name]={'truth':truth,'replicates':len(runs),'seeds':[v['seed'] for v in runs],'rmse_recomputed':rmse,'relative_rmse':rmse/truth,'coverage_recomputed':coverage,'powers':c['powers'],'shots_per_power':c['shots_per_power'],'A_calls_per_estimate':calls,'T_per_estimate':t,'CX_per_estimate':cx,'T_32_run_study':t*len(runs),'floor_seconds_per_estimate_at_1e8_T_s':t/1e8,'floor_ratio_to_reported_classical_setup_plus_dot':t/1e8/exact_seconds,'reported_resources':r}
    old_a=19390*139264;old_ref=costs([0,1,2,4,8,16],[2048]*6,0,47)
    return {'revision':11,'audit_kind':'Deterministic validation of frozen records; no experiment or sampling seed added','archive_sha256':hashlib.sha256(Path(archive).read_bytes()).hexdigest(),'archive_files':len(files),'archive_manifest_checked':len(hashes),'archive_manifest_unlisted':sorted(set(files)-{n.replace('\\','/').split('/',1)[1] for n in hashes}),'arithmetic_and_integrity_gate':'PASS' if not failures else 'FAIL','failures':failures,'external_source_gate':'INCOMPLETE' if missing else 'COMPLETE_RECOVERED' if recovery else 'COMPLETE','original_archive_missing_modules':original_missing,'source_recovery':recovery,'missing_external_modules':{k:sorted(v) for k,v in sorted(missing.items())},'reported_68_tests_150_hashes':'Historical logs recovered; 150 original hashes verified separately. Historical 68-test run not rerun or independently attested.' if recovery else 'NOT_ATTESTED: complete source release and original logs absent from submitted archive','cases':cases,'reported_classical_setup_plus_dot_seconds':exact_seconds,'classical_timing_note':'Sum of reported model median and dot median; not a fresh paired end-to-end timing','older_generic_preparation':{'A_T':19390,'A_calls':139264,'A_only_T':old_a,'A_only_floor_seconds':old_a/1e8,'ratio_to_0_2_ms_reference':old_a/1e8/.0002,'with_reflection_T':old_a+old_ref,'with_reflection_floor_seconds':(old_a+old_ref)/1e8},'sampling_note':'Saved ideal Bernoulli draws from exact Grover curves; not hardware shots or noisy full-circuit samples','validation_limits':['Optimized source dependencies are recovered; bounded resource, statevector and saved-count refit checks are recorded separately in phase1-source-recovery-check.json. External specialist certification remains pending.','This audit checks counts, stored-estimate RMSE, intervals and costs; it does not refit likelihoods.','32 observed interval outcomes do not establish nominal 95% coverage.','One T gate per classical sample is an illustrative mapping, not matched physical cost.','Prep bit-depth and Fisher schedule limits apply to tested configurations only.'],'phase1_status':'FROZEN_NO_NEW_EXPERIMENTS','research_decision':'CONTINUE_BOUNDED_RESEARCH','advantage_decision':'STOP_NO_END_TO_END_ADVANTAGE'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,default=ARCHIVE);p.add_argument('--out',type=Path,default=ROOT/'dist/phase1-freeze-audit.json');a=p.parse_args()
    result=audit(a.archive);a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['arithmetic_and_integrity_gate','archive_manifest_checked','external_source_gate','missing_external_modules','advantage_decision','failures']},indent=2))
    return 0 if not result['failures'] else 1
if __name__=='__main__':raise SystemExit(main())
