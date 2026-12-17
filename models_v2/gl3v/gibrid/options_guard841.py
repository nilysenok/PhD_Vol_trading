"""Separate round841 input purpose, checked before any numerical data reader."""
import json
from pathlib import Path
import subprocess
from .a1_input840 import REPO, ROOT, frozen, digest

DOC = ROOT/'prospective_841'
AUTH = DOC/'INPUT_READ_AUTH.json'
SCOPE = 'OPTIONS841_DEV_INPUT_ONLY'


def require(ok, reason):
    if not ok:
        raise ValueError('OPTIONS841_'+reason)


def preflight(caller=None):
    auth = json.loads(AUTH.read_text())
    require(auth['scope'] == SCOPE and auth['input_read_allowed'] is True,
            'INPUT_READ_NOT_GRANTED')
    frozen(AUTH)
    require(auth['endpoints'] == ['2016-12-31', '2018-12-31'] and
            auth['source_log_features_allowed'] is True and
            auth['past_native_features_allowed'] is True, 'INPUT_SCOPE')
    require(not any(auth[k] for k in ('current_Y_allowed', 'head_fit_allowed',
            'quality_allowed', 'significance_allowed', 'final_allowed', 'test2019_allowed',
            'OOS_allowed', 'closed_retrain_allowed')), 'INPUT_SCOPE_WIDENING')
    require(auth['source_availability'] == 'CBOE_CANONICAL_DATED_CLOSE_REPLAY_V1' and
            auth['raw_availability'] == 'DATED_AS_STORED_CONDITIONAL_REPLAY', 'CLOCK')
    top = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], cwd=REPO, text=True).strip()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=REPO, text=True).strip()
    require(Path(top).resolve() == REPO and branch == 'gl3-v-gibrid', 'WORKTREE')
    lock_path = DOC/'SOURCE_CODE_LOCK.json'
    frozen(lock_path)
    lock = json.loads(lock_path.read_text())
    require(lock['scope'] == SCOPE and auth['source_code_lock_sha256'] == digest(lock_path), 'CODE_LOCK')
    for relative, expected in lock['files'].items():
        path = REPO/relative
        frozen(path)
        require(digest(path) == expected, 'CODE_CHANGED:'+relative)
    if caller:
        path = Path(caller).resolve()
        require(str(path.relative_to(REPO)) in lock['files'], 'CALLER_NOT_LOCKED')
    freeze_path = DOC/'NUMERICAL_FREEZE.json'
    frozen(freeze_path)
    freeze = json.loads(freeze_path.read_text())
    require(freeze['root_approved'] is True and freeze['round'] == 841 and
            auth['numerical_freeze_sha256'] == digest(freeze_path), 'NUMERICAL_FREEZE')
    for relative, expected in freeze['files_sha256'].items():
        path = REPO/relative
        frozen(path)
        require(digest(path) == expected, 'SPEC_CHANGED:'+relative)
    review_path = REPO/auth['independent_actual_review']
    frozen(review_path)
    review = json.loads(review_path.read_text())
    require(review['scope'] == SCOPE and review['read_allowed'] is True and
            review['input_auth_sha256'] == digest(AUTH) and
            review['source_code_lock_sha256'] == digest(lock_path) and
            review['numerical_freeze_sha256'] == digest(freeze_path), 'INDEPENDENT_REVIEW')
    from .options_lineage841 import IDENTITY, snapshot
    frozen(IDENTITY)
    lineage = json.loads(IDENTITY.read_text())
    require(lineage == snapshot() and auth['lineage_identity_sha256'] == digest(IDENTITY)
            and review['lineage_identity_sha256'] == digest(IDENTITY), 'LINEAGE')
    from docs.plany.gibrid.source_cboe_dated_close_api import guard as source
    grant = source.HERE/'ROOT_MODEL_DEV_SOURCE_GRANT.json'
    permit, _ = source.authorize(grant)
    require(permit.grant_sha256 == auth['source_api_grant_sha256'] ==
            review['source_api_grant_sha256'], 'SOURCE_API_GRANT')
    return dict(scope=SCOPE, endpoints=auth['endpoints'], input_auth_sha256=digest(AUTH),
        source_code_lock_sha256=digest(lock_path), numerical_freeze_sha256=digest(freeze_path),
        lineage_manifest_path=str(IDENTITY), lineage_manifest_sha256=digest(IDENTITY),
        source_api_grant_path=str(grant), source_api_grant_sha256=permit.grant_sha256,
        source_path=lineage['source_path'], source_file_sha256=lineage['source_file_sha256'],
        keys_prefixes=lineage['keys_prefixes'], fixed17=lineage['fixed17'])
