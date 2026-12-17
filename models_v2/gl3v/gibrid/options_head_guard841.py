"""HEAD authority above independently validated, immutable round841 inputs."""
import json
from pathlib import Path
from .a1_input840 import REPO, ROOT, frozen, digest

DOC = ROOT/'prospective_841'
AUTH = DOC/'HEAD_READ_AUTH.json'
INPUT = ROOT/'early_841_inputs'
OUT = ROOT/'early_841_heads'
SCOPE = 'OPTIONS841_HEAD_DEV_ONLY'


def require(ok, reason):
    if not ok:
        raise ValueError('OPTIONS841_HEAD_'+reason)


def gates_ok(gates):
    expected = {(tag, h) for tag in ('full', 'T2019') for h in (1, 5, 22)}
    return (len(gates) == 6 and {(r['branch'], r['h']) for r in gates} == expected
            and all(type(r['h']) is int and type(r['quarters']) is int and type(r['total']) is int
                    and 0 <= r['quarters'] <= r['total'] and
                    r['passed'] is True and r['outer'] is True and
                    r['total'] == (4 if r['branch'] == 'full' else 12) and
                    4*r['quarters'] >= 3*r['total'] for r in gates))


def gate_signature(gates):
    return {(r['branch'], r['h']): (r['quarters'], r['total'], r['outer'], r['passed'])
            for r in gates}


def preflight(caller=None):
    auth = json.loads(AUTH.read_text())
    require(auth['scope'] == SCOPE and auth['read_allowed'] is True and
            auth['head_fit_allowed'] is True and auth['past_selected_Y_allowed'] is True,
            'FIT_NOT_GRANTED')
    frozen(AUTH)
    require(auth['endpoints'] == ['2016-12-31', '2018-12-31'] and
            all(auth[k] is False for k in ('current_Y_allowed', 'quality_allowed',
                'significance_allowed', 'final_allowed', 'test2019_allowed', 'OOS_allowed',
                'closed_retrain_allowed')), 'SCOPE_WIDENING')
    from .options_guard841 import preflight as input_gate
    base = input_gate()  # Original input-only authority remains unchanged.
    lock_path = DOC/'HEAD_CALLER_CODE_LOCK.json'
    frozen(lock_path)
    lock = json.loads(lock_path.read_text())
    require(lock['scope'] == 'OPTIONS841_HEAD_CALLER_ONLY' and
            lock['base_input_code_lock_sha256'] == base['source_code_lock_sha256'] and
            auth['head_caller_code_lock_sha256'] == digest(lock_path), 'CODE_LOCK')
    for relative, expected in lock['files'].items():
        path = REPO/relative
        frozen(path)
        require(digest(path) == expected, 'CODE_CHANGED:'+relative)
    if caller:
        require(str(Path(caller).resolve().relative_to(REPO)) in lock['files'], 'CALLER_NOT_LOCKED')
    manifest_path = INPUT/'manifest.json'
    proof_path = REPO/auth['input_independent_review']
    for path in (manifest_path, proof_path):
        frozen(path)
    manifest, proof = (json.loads(p.read_text()) for p in (manifest_path, proof_path))
    require(proof['scope'] == 'OPTIONS841_DEV_INPUT_ONLY' and proof['passed'] is True and
            proof['files'] == 54 and proof['global_potential_passed'] is True and
            gates_ok(proof['gates']), 'INDEPENDENT_GLOBAL_INPUTS')
    for flag in ('source_clock_verified', 'source_values_verified', 'native_private_lineage_verified',
                 'same_origin_h_verified', 'weights_geometry_rank_verified', 'all_civil_native_projection'):
        require(proof[flag] is True, 'INPUT_PROOF_FLAG:'+flag)
    require(all(proof[k] == 0 for k in ('current_Y_reads', 'head_fit', 'quality', 'final')),
            'INPUT_PROOF_SCOPE')
    bindings = dict(primary_manifest_sha256=digest(manifest_path),
        input_auth_sha256=base['input_auth_sha256'], source_code_lock_sha256=base['source_code_lock_sha256'],
        lineage_identity_sha256=base['lineage_manifest_sha256'],
        numerical_freeze_sha256=base['numerical_freeze_sha256'],
        source_api_grant_sha256=base['source_api_grant_sha256'])
    require(all(proof[k] == value for k, value in bindings.items()), 'INPUT_PROOF_BINDING')
    require(auth['input_independent_review_sha256'] == digest(proof_path), 'AUTH_INPUT_PROOF')
    require(manifest['scope'] == 'OPTIONS841_DEV_INPUT_ONLY' and manifest['permit'] == base and
            manifest['passed'] is True and gates_ok(manifest['gates']) and
            gate_signature(manifest['gates']) == gate_signature(proof['gates']) and
            all(manifest[k] == 0 for k in ('head_fit', 'current_Y_reads', 'quality', 'final')),
            'COMPLETE_TARGET_FREE_INPUT_MANIFEST')
    from .a1_native840 import expected_keys
    from .options_lineage841 import opaque, IDENTITY
    records = manifest['arrays']
    require(set(records) == expected_keys() and
            {p.name for p in INPUT.glob('*.npz')} == {key+'.npz' for key in records}, 'EXACT54')
    for key, row in records.items():
        require(row['file'] == key+'.npz' and opaque(INPUT/row['file']) == row['sha256'],
                'INPUT_ARTIFACT_CHANGED:'+key)
    review_path = REPO/auth['independent_actual_review']
    frozen(review_path)
    review = json.loads(review_path.read_text())
    require(review['scope'] == SCOPE and review['read_allowed'] is True and
            review['head_auth_sha256'] == digest(AUTH) and
            review['head_caller_code_lock_sha256'] == digest(lock_path) and
            review['input_manifest_sha256'] == digest(manifest_path) and
            review['input_independent_review_sha256'] == digest(proof_path), 'ACTUAL_HEAD_REVIEW')
    return dict(scope=SCOPE, base_input_permit=base, head_auth_sha256=digest(AUTH),
        head_caller_code_lock_sha256=digest(lock_path), input_manifest_sha256=digest(manifest_path),
        input_independent_review_sha256=digest(proof_path)), records, json.loads(IDENTITY.read_text())
