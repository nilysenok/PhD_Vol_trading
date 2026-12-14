"""Selected-only C128 code/fact/environment proof, no ETL or execution at import."""
import json
from pathlib import Path
from c104_provenance import source_closure, sha, selected_digest
from c110_provenance import provenance as baseline, environment
from c128_spec import R_YEARS

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent


def contracts():
    from c110_provenance import contracts as inherited
    return tuple(sorted(set(inherited())|{BASE.parent/'kartochki/C118.md',BASE.parent/'kartochki/C116.md',BASE.parent/'kartochki/C128.md', BASE.parent/'kartochki/C120.md', BASE.parent/'kartochki/C121.md', BASE.parent/'ANALIZ_R.md', BASE.parent/'kartochki/C124.md', BASE.parent/'kartochki/ANALIZ_C128.md', BASE/'c126_report.md', BASE.parent/'kartochki/C126.md', BASE/'base128_report.md', BASE/'c127_bound_report.md', BASE.parent/'kartochki/C125.md', BASE.parent/'cel/otchet_C121_C125.md', BASE/'c128_direction_review.md',
        BASE.parent/'kartochki/C112.md', BASE.parent/'kartochki/C113.md', BASE.parent/'kartochki/C119.md', BASE.parent/'kartochki/R39.md', BASE.parent/'kartochki/C114.md',
        BASE/'c128_card_review.md', BASE.parent/'zadaniya/C128_PIPELINE.md'}))


def source_bindings():
    seeds = [*BASE.glob('c128*.py'), *ROOT.glob('tests/diap/test_c128*.py')]
    return {str(p.relative_to(ROOT)): sha(p) for p in
        source_closure(seeds, folders=[BASE, ROOT/'scripts/diap', ROOT/'tests/diap'])}


def fingerprint(descriptors=None):
    from c110_stage import control_descriptors
    return dict(code_sha256=source_bindings(), control_descriptors=control_descriptors() if descriptors is None else descriptors,
        contract_sha256={str(p.relative_to(ROOT)): sha(p) for p in contracts()},
        card_sha256=sha(ROOT/'docs/plany/diap/kartochki/C128.md'), environment=environment())


def proof_guard(path):
    proof = json.loads(Path(path).read_text())
    current = fingerprint()
    if proof.get('status') != 'PASS' or proof.get('check', {}).get('returncode') != 0:
        raise PermissionError('C128 complete executed synthetic PASS required')
    if proof.get('source_stable') is not True or proof['check'].get('integration') != {
            'C128_BOTH_CASH_PASS': 1, 'C128_BOTH_POSITIVE_PASS': 1}:
        raise PermissionError('Missing positive or empty generated C128 integration')
    if sha(Path(path).parent/'CHECK.log') != proof['check']['log_sha256']:
        raise PermissionError('C128 CHECK log changed')
    for key, wanted in current.items():
        if proof.get(key) != wanted:
            raise PermissionError('C128 bound source/facts/card/environment changed: '+key)
    return dict(synthetic_proof=str(path), synthetic_proof_sha256=sha(path), synthetic=proof)


def provenance(full, standard, original, sources, operations):
    value = baseline(full, standard, original, sources, operations)
    value.update(round='C128', control_descriptors=operations, code_sha256=source_bindings(),
        contract_sha256={str(p.relative_to(ROOT)): sha(p) for p in contracts()},
        environment=environment(), policy_years=list(R_YEARS),
        source_policy='C118 evening and daytime; loss memory and group recovery',
        shared_boundaries='bounded unit/rate ETL; canonical I/P/ST definition; public E controls',
        source_proof='per-role native110 levels; independent128 signals/actions/book')
    return value
