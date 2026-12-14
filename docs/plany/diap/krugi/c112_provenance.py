"""Selected-only C112 code/fact/environment proof, no ETL or execution at import."""
import json
from pathlib import Path
from c104_provenance import source_closure, sha, selected_digest
from c110_provenance import provenance as baseline, environment
from c112_spec import R_YEARS

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent


def contracts():
    from c110_provenance import contracts as inherited
    return tuple(sorted(set(inherited())|{ROOT/'docs/plany/diap/kartochki/C112.md',
        ROOT/'docs/plany/diap/zadaniya/C112_IMPLEMENTATION_20261211.md',
        BASE/'c112_fresh_review.md', BASE/'c112_design_research.md'}))


def source_bindings():
    seeds = [BASE/'c112_reproduce.py', BASE/'c112_proof.py', BASE/'c112_independent.py',
             ROOT/'tests/diap/test_c112_research.py']
    return {str(p.relative_to(ROOT)): sha(p) for p in
        source_closure(seeds, folders=[BASE, ROOT/'scripts/diap', ROOT/'tests/diap'])}


def fingerprint(descriptors=None):
    from c110_stage import control_descriptors
    return dict(code_sha256=source_bindings(), control_descriptors=control_descriptors() if descriptors is None else descriptors,
        contract_sha256={str(p.relative_to(ROOT)): sha(p) for p in contracts()},
        card_sha256=sha(ROOT/'docs/plany/diap/kartochki/C112.md'), environment=environment())


def proof_guard(path):
    proof = json.loads(Path(path).read_text())
    current = fingerprint()
    if proof.get('status') != 'PASS' or proof.get('check', {}).get('returncode') != 0:
        raise PermissionError('C112 complete executed synthetic PASS required')
    if proof.get('source_stable') is not True or proof['check'].get('integration') != {
            'C112_BOTH_CASH_PASS': 1, 'C112_BOTH_POSITIVE_PASS': 1}:
        raise PermissionError('Missing positive or empty generated C112 integration')
    if sha(Path(path).parent/'CHECK.log') != proof['check']['log_sha256']:
        raise PermissionError('C112 CHECK log changed')
    for key, wanted in current.items():
        if proof.get(key) != wanted:
            raise PermissionError('C112 bound source/facts/card/environment changed: '+key)
    return dict(synthetic_proof=str(path), synthetic_proof_sha256=sha(path), synthetic=proof)


def provenance(full, standard, original, sources, operations):
    value = baseline(full, standard, original, sources, operations)
    value.update(round='C112', control_descriptors=operations, code_sha256=source_bindings(),
        contract_sha256={str(p.relative_to(ROOT)): sha(p) for p in contracts()},
        environment=environment(), policy_years=list(R_YEARS), fit_requests=0,
        teacher_requests=0, trained_heads=0,
        source_policy='native110 first-source; deterministic acceptance112; B0 holding',
        shared_boundaries='bounded unit/rate ETL; canonical I/P/ST definition; public E controls',
        source_proof='per-role110native source; independent112actions/book required')
    return value
