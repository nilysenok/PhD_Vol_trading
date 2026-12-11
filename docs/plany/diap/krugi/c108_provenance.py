"""Selected-only C108 fingerprints and combined-role source/fact coverage."""
from pathlib import Path
import platform
from importlib.metadata import version
import numpy as np
import pandas as pd
from c105_provenance import provenance as shared_inputs
from c104_provenance import source_closure, sha

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent


def contracts():
    return tuple(ROOT/path for path in (
        'docs/plany/diap/kartochki/C108.md',
        'docs/plany/diap/zadaniya/C108_IMPLEMENTATION_20261211.md',
        'docs/plany/diap/celi_chestnyj.csv',
        'docs/plany/diap/krugi/c103_unit_actions.json',
        'docs/plany/diap/kartochki/C105_RATE_VIEW.md',
        'docs/plany/diap/krugi/c105_rate_actions.json',
        'docs/plany/diap/krugi/key_rate_2014_2017_primary.csv',
        'docs/plany/diap/kartochki/C104.md',
        'docs/plany/diap/kartochki/C105.md'))


def combined_sources():
    seeds = [BASE/'c108_reproduce.py', BASE/'c108_proof.py', BASE/'c108_independent_run.py',
             ROOT/'tests/diap/test_c108_research.py']
    return source_closure(seeds, folders=[BASE, ROOT/'scripts/diap', ROOT/'tests/diap'])


def provenance(full, standard, original, sources, operations):
    result = shared_inputs(full, standard, original, sources, operations)
    result.update(round='C108', teacher='isolated whole-campaign UNIT EXCESS n-e*calendarRF')
    result['paper_namespace'] = 'counterfactual_unit_excess'
    result['policy_years'] = list(range(2015, 2022))
    result['environment'] = environment()
    result['code_sha256'] = {str(path.relative_to(ROOT)): sha(path) for path in combined_sources()}
    result['contract_sha256'].update({str(path.relative_to(ROOT)): sha(path) for path in contracts()})
    return result


def environment():
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                pyarrow=version('pyarrow'), numba=version('numba'))

