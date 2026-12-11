"""C109 selected-only provenance; complete combined source and contract scope."""
from pathlib import Path
from c105_provenance import provenance as shared_inputs
from c104_provenance import source_closure, sha
from c107_provenance import environment
from c109_inputs import input_proof
from c109_spec import R_YEARS

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent


def contracts():
    paths = ['docs/plany/diap/kartochki/C109.md',
        'docs/plany/diap/zadaniya/C109_IMPLEMENTATION_20261211.md',
        'docs/plany/diap/celi_chestnyj.csv', 'docs/plany/diap/krugi/c103_unit_actions.json',
        'docs/plany/diap/kartochki/C105_RATE_VIEW.md', 'docs/plany/diap/krugi/c105_rate_actions.json',
        'docs/plany/diap/krugi/key_rate_2014_2017_primary.csv']
    paths += [f'docs/plany/diap/kartochki/C{i}.md' for i in range(104, 109)]
    return tuple(ROOT/path for path in paths)


def combined_sources():
    seeds = [BASE/'c109_reproduce.py', BASE/'c109_proof.py', BASE/'c109_independent_run.py',
             ROOT/'tests/diap/test_c109_research.py']
    return source_closure(seeds, folders=[BASE, ROOT/'scripts/diap', ROOT/'tests/diap'])


def provenance(full, standard, original, sources, operations):
    result = shared_inputs(full, standard, original, sources, operations)
    result.update(round='C109', teacher='isolated UNITEXCESS and nominal-active day utility',
        paper_namespace='c109_counterfactual_unit_excess_and_day_utility',
        policy_years=list(R_YEARS), environment=environment())
    result['input_arrays'] = {name: input_proof(market) for name, market in
        (('full', full), ('standard', standard), ('original', original))}
    result['code_sha256'] = {str(path.relative_to(ROOT)): sha(path) for path in combined_sources()}
    result['contract_sha256'].update({str(path.relative_to(ROOT)): sha(path) for path in contracts()})
    return result
