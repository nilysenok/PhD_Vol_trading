"""Separate841 QUALITY authority before numerical/current-target reader imports."""
import json
from pathlib import Path
from .a1_input840 import REPO, ROOT, frozen, digest

DOC = ROOT/'prospective_841'
AUTH = DOC/'QUALITY_READ_AUTH.json'
OUT = ROOT/'deep_841/data'
SCOPE = 'OPTIONS841_DEV_QUALITY_ONLY'


def require(ok, reason):
    if not ok: raise ValueError('OPTIONS841_QUALITY_'+reason)


def auth_gate(auth):
    require(auth['scope'] == SCOPE and auth['read_allowed'] is True and
        auth['quality_allowed'] is True and auth['current_Y_allowed'] is True, 'READ_NOT_GRANTED')
    require(auth['endpoints'] == ['2016-12-31','2018-12-31'] and
        auth['counter_before'] == 227246 and auth['planned_ledger'] == 1296 and
        auth['counter_after'] == 228542, 'ENDPOINT_COUNTER')
    require(all(auth[k] is False for k in ('head_fit_allowed','significance_allowed','final_allowed',
        'test2019_allowed','OOS_allowed','closed_retrain_allowed')), 'SCOPE_WIDENING')


def proof_gate(proof, manifest, permit, manifest_sha):
    from .options_head_guard841 import gates_ok, gate_signature
    require(proof['scope'] == 'OPTIONS841_HEAD_DEV_ONLY' and proof['passed'] is True and
        proof['global_support_passed'] is True and proof['files'] == 54 and gates_ok(proof['gates']),
        'INDEPENDENT_HEAD_SUPPORT')
    require(all(proof[flag] is True for flag in ('original_Decimal40_certified',
        'exact_native_selected_responses','immutable_input_versions','all_civil_native_projection',
        'A_ONLY_honest')), 'HEAD_PROOF_FLAGS')
    require(all(proof[k] == 0 for k in ('current_Y_reads','quality','final')), 'HEAD_PROOF_SCOPE')
    expected = dict(primary_manifest_sha256=manifest_sha,
        head_auth_sha256=permit['head_auth_sha256'],
        head_caller_code_lock_sha256=permit['head_caller_code_lock_sha256'],
        input_manifest_sha256=permit['input_manifest_sha256'],
        input_independent_review_sha256=permit['input_independent_review_sha256'])
    require(all(proof[k] == value for k,value in expected.items()), 'HEAD_PROOF_BINDING')
    require(manifest['scope'] == 'OPTIONS841_HEAD_NO_QUALITY' and manifest['permit'] == permit and
        manifest['passed'] is True and gates_ok(manifest['gates']) and
        gate_signature(manifest['gates']) == gate_signature(proof['gates']) and
        all(manifest[k] == 0 for k in ('current_Y_reads','quality','final')), 'HEAD_MANIFEST')


def preflight(caller=None):
    auth = json.loads(AUTH.read_text()); auth_gate(auth); frozen(AUTH)
    lock_path = DOC/'QUALITY_CALLER_CODE_LOCK.json'; frozen(lock_path)
    lock = json.loads(lock_path.read_text())
    require(lock['scope'] == 'OPTIONS841_QUALITY_CALLER_ONLY' and
        auth['quality_caller_code_lock_sha256'] == digest(lock_path), 'CALLER_LOCK')
    for relative, expected in lock['files'].items():
        path = REPO/relative; frozen(path)
        require(digest(path) == expected, 'CODE_CHANGED:'+relative)
    if caller:
        require(str(Path(caller).resolve().relative_to(REPO)) in lock['files'], 'CALLER_NOT_LOCKED')
    from .options_head_guard841 import preflight as head_gate, OUT as head_out
    from .options_lineage841 import opaque
    permit, inputs, lineage = head_gate()  # No QUALITY caller inserted into frozen HEAD lock.
    require(lock['base_head_lock_sha256'] == permit['head_caller_code_lock_sha256'], 'BASE_HEAD_LOCK')
    head_path, proof_path = head_out/'manifest.json', REPO/auth['head_independent_review']
    for path in (head_path,proof_path): frozen(path)
    manifest, proof = json.loads(head_path.read_text()), json.loads(proof_path.read_text())
    proof_gate(proof, manifest, permit, digest(head_path))
    require(auth['head_independent_review_sha256'] == digest(proof_path), 'AUTH_HEAD_PROOF')
    from .a1_native840 import expected_keys
    records = manifest['arrays']
    require(set(records) == set(inputs) == expected_keys() and
        {p.name for p in head_out.glob('*.npz')} == {key+'.npz' for key in records}, 'EXACT54')
    for key,row in records.items():
        require(row['file'] == key+'.npz' and opaque(head_out/row['file']) == row['sha256'],
                'HEAD_ARTIFACT_CHANGED:'+key)
    from .options_quality_refs841 import IDENTITY, snapshot
    frozen(IDENTITY); identity = json.loads(IDENTITY.read_text())
    require(identity == snapshot() and auth['reference_identity_sha256'] == digest(IDENTITY), 'REFERENCES')
    review_path = REPO/auth['independent_actual_review']; frozen(review_path)
    review = json.loads(review_path.read_text())
    bindings = dict(quality_auth_sha256=digest(AUTH), quality_caller_code_lock_sha256=digest(lock_path),
        head_manifest_sha256=digest(head_path), head_independent_review_sha256=digest(proof_path),
        reference_identity_sha256=digest(IDENTITY))
    require(review['scope'] == SCOPE and review['read_allowed'] is True and
        all(review[k] == v for k,v in bindings.items()), 'ACTUAL_REVIEW_BINDING')
    return dict(scope=SCOPE, base_head_permit=permit, **bindings), records, identity, lineage
