"""Build deterministic, synthetic cross-peril dashboard comparisons."""
import json
from pathlib import Path
import numpy as np
from .benchmark import model, SCENARIOS
from .cross_peril import brief_extension, build_joint_network, dense_reference
from .tensor_engine import contract_joint_targets, dense

ROOT = Path(__file__).resolve().parents[1]

def build():
    cases = {}
    for scenario in SCENARIOS:
        _,probability,payoffs = model(scenario)
        eq,rain,groups = brief_extension(scenario=scenario)
        cores,network = build_joint_network(eq,rain,groups)
        values,diagnostics = contract_joint_targets(cores,scenario)
        reference = dense_reference(eq,rain,groups)
        error = float(np.max(abs(dense(cores)-reference)))
        if error > 1e-12:
            raise RuntimeError('Global generator parity failed for '+scenario)
        cases[scenario] = {
            'brief': {'targets':(probability@payoffs).tolist(), 'label':'Brief model - perils independent'},
            'cross_peril': {'targets':values.tolist(), 'label':'Cross-peril shared group - synthetic',
                'network':network, 'mass':diagnostics['histogram_mass'],
                'max_absolute_distribution_error_vs_global_generator':error}}
    output = {'scope':'Two-country model comparison; Phase 2 synthetic extension',
        'seed':None, 'seed_note':'Deterministic exact calculation, no random sampling',
        'countries':['Kyrgyz Republic','Tajikistan'], 'years':3,
        'parameters':{'annual_shared_rate':0.002,'p_eq':0.6,'p_rain':0.4,'p_both':0.24},
        'marginal_policy':'Deduct marked rates from private rates; preserve each country individual peril marginal',
        'target_names':['Expected principal loss','Joint attachment','Loss exceeds USD 80m','Expected loss above USD 80m','Joint exhaustion'],
        'scenarios':cases}
    (ROOT/'dist/cross-peril-comparison.json').write_text(json.dumps(output,indent=2)+'\n')
    return output

if __name__ == '__main__':
    result = build()
    print('Built five scenario comparisons; independent global generator checks passed.')
