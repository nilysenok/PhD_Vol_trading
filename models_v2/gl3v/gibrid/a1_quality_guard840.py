"""QUALITY gate before any forecast/target array reader; final scopes closed."""
import json
from .a1_input840 import REPO, ROOT, DOC, frozen, digest

AUTH = DOC/'QUALITY_READ_AUTH.json'
OUT = ROOT/'deep_840_A1/data'


def preflight(caller):
    auth = json.loads(AUTH.read_text())
    if not (auth['scope'] == 'A1_DEV_QUALITY_ONLY' and auth['read_allowed'] is True and
            auth['quality_allowed'] is True and auth['current_Y_allowed'] is True):
        raise ValueError('A1_QUALITY_READ_NOT_GRANTED')
    frozen(AUTH)
    if auth['endpoints'] != ['2016-12-31', '2018-12-31'] or any(auth[k] for k in
            ('significance_allowed', 'final_allowed', 'test2019_allowed', 'OOS_allowed', 'closed_retrain_allowed')):
        raise ValueError('A1_QUALITY_SCOPE_WIDENING')
    from .a1_head_guard840 import preflight as head_preflight, opaque
    permit, _, native = head_preflight(caller)
    if opaque(permit['source_path']) != permit['source_file_sha256']:
        raise ValueError('A1_QUALITY_RAW_SOURCE_VERSION_CHANGED')
    lock_path = DOC/'QUALITY_CALLER_CODE_LOCK.json'
    frozen(lock_path)
    lock = json.loads(lock_path.read_text())
    if not (lock['scope'] == 'A1_DEV_QUALITY_CALLER_ONLY' and
            lock['base_process_lock_sha256'] == permit['source_code_lock_sha256'] and
            lock['base_head_lock_sha256'] == permit['head_caller_code_lock_sha256'] and
            auth['quality_caller_code_lock_sha256'] == digest(lock_path)):
        raise ValueError('A1_QUALITY_CALLER_LOCK')
    for relative, expected in lock['files'].items():
        path = REPO/relative
        frozen(path)
        if digest(path) != expected:
            raise ValueError('A1_QUALITY_CODE_CHANGED:'+relative)
    review_path = REPO/auth['independent_actual_review']
    frozen(review_path)
    review = json.loads(review_path.read_text())
    if not (review['scope'] == 'A1_DEV_QUALITY_ONLY' and review['read_allowed'] is True and
            review['quality_auth_sha256'] == digest(AUTH) and
            review['quality_caller_code_lock_sha256'] == digest(lock_path)):
        raise ValueError('A1_QUALITY_AUTH_REVIEW_BINDING')
    head_manifest_path = ROOT/'early_840_A1/manifest.json'
    proof_path = REPO/auth['head_independent_review']
    for path in (head_manifest_path, proof_path):
        frozen(path)
    manifest, proof = json.loads(head_manifest_path.read_text()), json.loads(proof_path.read_text())
    if not (proof['passed'] is True and proof['global_support_passed'] is True and proof['files'] == 54 and
            len(proof['gates']) == 6 and all(g['passed'] is True for g in proof['gates']) and
            proof['primary_manifest_sha256'] == digest(head_manifest_path) and
            proof['head_auth_sha256'] == digest(DOC/'HEAD_READ_AUTH.json') and
            proof['head_caller_code_lock_sha256'] == permit['head_caller_code_lock_sha256'] and
            proof['process_proof_sha256'] == permit['process_independent_review_sha256']):
        raise ValueError('A1_QUALITY_INDEPENDENT_HEAD_SUPPORT')
    for flag in ('raw_S01_selected_targets', 'canonical_h_anchor', 'decoded_decimal_certified',
                 'immutable_process_inputs', 'civil_native_projection', 'C_ONLY_honest'):
        if proof[flag] is not True:
            raise ValueError('A1_QUALITY_HEAD_PROOF_FLAG:'+flag)
    if any(proof[k] for k in ('current_Y_reads', 'quality', 'final')):
        raise ValueError('A1_QUALITY_HEAD_PROOF_SCOPE')
    if not (auth['head_independent_review_sha256'] == digest(proof_path) and
            review['head_independent_review_sha256'] == digest(proof_path) and
            review['head_manifest_sha256'] == digest(head_manifest_path)):
        raise ValueError('A1_QUALITY_HEAD_REVIEW_HASH')
    if manifest['scope'] != 'A1_HEAD_NO_QUALITY' or manifest['permit'] != permit or manifest['passed'] is not True:
        raise ValueError('A1_QUALITY_HEAD_MANIFEST')
    from .a1_native840 import expected_keys
    records = manifest['arrays']
    if set(records) != expected_keys():
        raise ValueError('A1_QUALITY_EXACT54')
    for key, row in records.items():
        if row['file'] != key+'.npz' or opaque(head_manifest_path.parent/row['file']) != row['sha256']:
            raise ValueError('A1_QUALITY_HEAD_ARTIFACT_CHANGED:'+key)
    from .a1_quality_refs840 import IDENTITY, snapshot
    frozen(IDENTITY)
    identity = json.loads(IDENTITY.read_text())
    if identity != snapshot() or not (auth['reference_identity_sha256'] == digest(IDENTITY) and
                                     review['reference_identity_sha256'] == digest(IDENTITY)):
        raise ValueError('A1_QUALITY_REFERENCE_IDENTITY')
    return dict(scope='A1_DEV_QUALITY_ONLY', quality_auth_sha256=digest(AUTH),
        quality_caller_code_lock_sha256=digest(lock_path), head_manifest_sha256=digest(head_manifest_path),
        head_independent_review_sha256=digest(proof_path), reference_identity_sha256=digest(IDENTITY),
        base_head_permit=permit), records, identity['arrays'], native
