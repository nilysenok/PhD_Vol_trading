"""Selected-only C113 code/fact/environment proof, no ETL or execution at import."""
import json
from pathlib import Path
from c104_provenance import source_closure, sha, selected_digest
from c110_provenance import provenance as baseline, environment
from c113_spec import R_YEARS

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent


def contracts():
    from c110_provenance import contracts as inherited
    return tuple(sorted(set(inherited())|{BASE.parent/'kartochki/C113.md',
        BASE.parent/'kartochki/C111.md',BASE/'c113_background_design.md',BASE/'c113_card_review.md',
        BASE/'c113_support_bounds.json',BASE.parent/'state/c113_root_recheck_GATES.md',
        BASE/'c113_fresh_review.md',*(BASE.parent/'zadaniya'/('C113_'+name+'.md')
        for name in ('SUPPORT','METADATA','MODELS','PIPELINE'))}))


def source_bindings():
    seeds = [*BASE.glob('c113*.py'), *ROOT.glob('tests/diap/test_c113*.py')]
    return {str(p.relative_to(ROOT)): sha(p) for p in
        source_closure(seeds, folders=[BASE, ROOT/'scripts/diap', ROOT/'tests/diap'])}


def fingerprint(descriptors=None):
    from c110_stage import control_descriptors
    return dict(code_sha256=source_bindings(), control_descriptors=control_descriptors() if descriptors is None else descriptors,
        contract_sha256={str(p.relative_to(ROOT)): sha(p) for p in contracts()},
        card_sha256=sha(ROOT/'docs/plany/diap/kartochki/C113.md'), environment=environment())


def proof_guard(path):
    proof = json.loads(Path(path).read_text())
    current = fingerprint()
    if proof.get('status') != 'PASS' or proof.get('check', {}).get('returncode') != 0:
        raise PermissionError('C113 complete executed synthetic PASS required')
    if proof.get('source_stable') is not True or proof['check'].get('integration') != {
            'C113_BOTH_CASH_PASS': 1, 'C113_BOTH_POSITIVE_PASS': 1}:
        raise PermissionError('Missing positive or empty generated C113 integration')
    if sha(Path(path).parent/'CHECK.log') != proof['check']['log_sha256']:
        raise PermissionError('C113 CHECK log changed')
    for key, wanted in current.items():
        if proof.get(key) != wanted:
            raise PermissionError('C113 bound source/facts/card/environment changed: '+key)
    return dict(synthetic_proof=str(path), synthetic_proof_sha256=sha(path), synthetic=proof)


def provenance(full, standard, original, sources, operations):
    value = baseline(full, standard, original, sources, operations)
    value.update(round='C113', control_descriptors=operations, code_sha256=source_bindings(),
        contract_sha256={str(p.relative_to(ROOT)): sha(p) for p in contracts()},
        environment=environment(), policy_years=list(R_YEARS),
        source_policy='native110 first-source; BGv1; B0 holding',
        shared_boundaries='bounded unit/rate ETL; canonical I/P/ST definition; public E controls',
        source_proof='per-role110native source; independent113teacher/model/actions/book')
    return value
