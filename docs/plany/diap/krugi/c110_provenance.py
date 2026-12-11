"""Selected-only C110 input provenance and strict pre-ETL synthetic proof gate."""
import json
import platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from c104_provenance import provenance as common, sha, source_closure, selected_digest
from c106_spec import GOALS
from c110_spec import SOURCE_FIELDS

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent


def environment():
    return dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
        pyarrow=version('pyarrow'), numba=version('numba'), llvmlite=version('llvmlite'))


def contracts():
    return (ROOT/'docs/plany/diap/kartochki/C110.md',
        *(ROOT/f'docs/plany/diap/kartochki/C{n}.md' for n in range(105, 110)),
        ROOT/'docs/plany/diap/celi_chestnyj.csv', BASE/'c103_unit_actions.json',
        ROOT/'docs/plany/diap/kartochki/C105_RATE_VIEW.md', BASE/'c105_rate_actions.json',
        BASE/'key_rate_2014_2017_primary.csv')


def source_bindings():
    return {str(p.relative_to(ROOT)): sha(p)
            for p in source_closure([BASE/'c110_reproduce.py'])}


def proof_guard(path):
    path = Path(path)
    proof = json.loads(path.read_text())
    required = {'status', 'check', 'code_sha256', 'contract_sha256', 'environment', 'card_sha256'}
    if not required.issubset(proof) or proof['status'] != 'PASS':
        raise ValueError('Missing complete executed synthetic proof')
    check = proof['check']
    if check.get('returncode') != 0 or not all(k in check for k in ('command', 'stdout', 'stderr', 'elapsed_seconds')):
        raise ValueError('Synthetic CHECK must actually complete successfully')
    if proof['environment'] != environment():
        raise ValueError('Synthetic environment differs/missing library versions')
    expected = source_bindings()
    if not set(expected).issubset(proof['code_sha256']):
        raise ValueError('Author source closure missing from synthetic proof')
    if not any(Path(k).name.startswith('c110_independent') for k in proof['code_sha256']):
        raise ValueError('Independent source closure absent from proof')
    required_contracts = {str(p.relative_to(ROOT)) for p in contracts()}
    if not required_contracts.issubset(proof['contract_sha256']):
        raise ValueError('Incomplete governing contract bindings')
    for section in ('code_sha256', 'contract_sha256'):
        for relative, expected_sha in proof[section].items():
            file = (ROOT/relative).resolve()
            if not file.is_relative_to(ROOT) or sha(file) != expected_sha:
                raise ValueError('Synthetic bound source/contract changed: '+relative)
    if proof['card_sha256'] != sha(ROOT/'docs/plany/diap/kartochki/C110.md'):
        raise ValueError('Synthetic card SHA mismatch')
    return dict(proof_sha256=sha(path), environment=environment(), proof=proof)


def provenance(full, standard, original, sources, operations):
    result = common(full, standard, original, sources, operations,
                    seeds=[BASE/'c110_reproduce.py'])
    if result['target_csv']['values'] != GOALS:
        raise ValueError('C110 cannot change goals/primary measure')
    for path in contracts():
        result['contract_sha256'][str(path.relative_to(ROOT))] = sha(path)
    raw = {t: b[[k for k in SOURCE_FIELDS if k in b]] for t, b in sorted(full['bary'].items())}
    result.update(round='C110', candidate_raw_digest=selected_digest(raw), environment=environment(),
        source_policy='native standard first volume-qualified, before common/window; B0 UNKNOWN',
        source_features=list(SOURCE_FIELDS), candidate_units='binary0/1; fixed weight1/17',
        shared_boundaries='bounded unit/rate ETL, canonical I/P/ST, isolated teacher I; public E controls only')
    result['rate_view'] = dict(sources['rate_view_proof'], selected_hashes={key: selected_digest(sources[key])
        for key in ('rate_base_nominal', 'rate_adjusted_nominal', 'rate_base_calendar', 'rate_adjusted_calendar')})
    return result
