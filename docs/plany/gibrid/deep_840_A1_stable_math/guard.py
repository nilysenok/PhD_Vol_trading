"""Technical arithmetic recovery only; scientific authority remains SAME QUALITY."""
import json
from models_v2.gl3v.gibrid.a1_input840 import REPO, ROOT, digest, frozen

HERE = ROOT/'deep_840_A1_stable_math'
OUT = ROOT/'deep_840_A1/diagnostics_recovery1'
LOCK = HERE/'CODE_LOCK.json'
APPROVAL = HERE/'TECHNICAL_RECOVERY_APPROVAL.json'
REVIEW = ROOT/'review_840_A1/deep_stable_math_validation.json'
STOP = HERE/'ORIGINAL_STOP_SNAPSHOT.json'


def approval_gate(approval, review, lock, expected):
    if not (approval['scope'] == 'A1_DEEP_TECHNICAL_MATMUL_RECOVERY1' and
            approval['technical_recovery_allowed'] is True and
            approval['output'] == 'docs/plany/gibrid/deep_840_A1/diagnostics_recovery1'):
        raise ValueError('A1_DEEP_TECHNICAL_RECOVERY_NOT_APPROVED')
    for field in ('new_fit_allowed', 'scientific_rule_change', 'source_model_admission',
                  'final_allowed', 'warning_suppression_allowed', 'tolerance_change_allowed'):
        if approval[field] is not False:
            raise ValueError('A1_DEEP_TECHNICAL_SCOPE:'+field)
    if not (review['passed'] is True and review['preparation_only'] is True and
            review['code_lock_sha256'] == expected['code_lock_sha256'] and
            approval['code_lock_sha256'] == expected['code_lock_sha256'] and
            approval['independent_review_sha256'] == expected['review_sha256']):
        raise ValueError('A1_DEEP_TECHNICAL_REVIEW_BINDING')
    for field in ('same_quality_auth_sha256', 'original_stop_snapshot_sha256'):
        if not (approval[field] == review[field] == lock[field] == expected[field]):
            raise ValueError('A1_DEEP_TECHNICAL_IDENTITY:'+field)


def preflight(caller):
    for path in (LOCK, APPROVAL, REVIEW, STOP):
        frozen(path)
    lock, approval, review, stop = (json.loads(p.read_text()) for p in (LOCK, APPROVAL, REVIEW, STOP))
    for relative, sha in lock['files'].items():
        path = REPO/relative
        frozen(path)
        if digest(path) != sha:
            raise ValueError('A1_DEEP_STABLE_CODE_CHANGED:'+relative)
    expected = dict(code_lock_sha256=digest(LOCK), review_sha256=digest(REVIEW),
        same_quality_auth_sha256=digest(ROOT/'prospective_840_A1/QUALITY_READ_AUTH.json'),
        original_stop_snapshot_sha256=digest(STOP))
    approval_gate(approval, review, lock, expected)
    original = ROOT/'deep_840_A1/diagnostics'
    files = {str(p.relative_to(REPO)): digest(p) for p in original.rglob('*') if p.is_file()}
    if files != stop['original_diagnostics_files_sha256']:
        raise ValueError('A1_DEEP_ORIGINAL_STOP_FILES_CHANGED')
    if digest(ROOT/'deep_840_A1/CODE_LOCK.json') != stop['original_pure_lock_sha256']:
        raise ValueError('A1_DEEP_ORIGINAL_PURE_CHANGED')
    if digest(ROOT/'deep_840_A1/IO_CODE_LOCK.json') != stop['original_io_lock_sha256']:
        raise ValueError('A1_DEEP_ORIGINAL_IO_CHANGED')
    from ..deep_840_A1.io_guard import preflight as original_preflight
    package = original_preflight(caller)
    package[0].update(technical_recovery_scope=approval['scope'],
        technical_approval_sha256=digest(APPROVAL), recovery_code_lock_sha256=digest(LOCK),
        recovery_review_sha256=digest(REVIEW), original_stop_snapshot_sha256=digest(STOP),
        arithmetic='math.fsum of the same 2/3 finite products; no warning suppression')
    return package
