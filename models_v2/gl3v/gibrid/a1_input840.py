"""Metadata-only A1 purpose gate; no source/model/panel imports."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO/'docs/plany/gibrid'
DOC = ROOT/'prospective_840_A1'
SCOPE = 'A1_OWN_RAW_DEV_ONLY'
ENDS = ('2016-12-31', '2018-12-31')
SPEC = ('ESTIMATOR.md', 'HEAD.md', 'DEEP_PLAN.md')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def frozen(path):
    path = path.resolve()
    if not path.is_relative_to(REPO.resolve()):
        raise ValueError('A1_METADATA_OUTSIDE_REPO')
    old = subprocess.check_output(['git', 'show', 'HEAD:'+str(path.relative_to(REPO))], cwd=REPO)
    if old != path.read_bytes():
        raise ValueError('A1_UNCOMMITTED_METADATA:'+str(path))


def preflight(stage='process', caller=None):
    if stage not in ('process', 'head'):
        raise ValueError('A1_UNKNOWN_STAGE')
    top = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], cwd=REPO, text=True).strip()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=REPO, text=True).strip()
    if Path(top).resolve() != REPO or branch != 'gl3-v-gibrid':
        raise ValueError('A1_WORKTREE')
    auth_path = DOC/('READ_AUTH.json' if stage == 'process' else 'HEAD_READ_AUTH.json')
    auth = json.loads(auth_path.read_text())
    if auth['scope'] != SCOPE or auth['read_allowed'] is not True:
        raise ValueError('A1_PROCESS_READ_NOT_GRANTED')
    frozen(auth_path)
    if auth['endpoints'] != list(ENDS) or auth['availability_kind'] != 'DATED_AS_STORED_CONDITIONAL_REPLAY':
        raise ValueError('A1_ENDPOINT_CLOCK')
    if any(auth[k] for k in ('quality_allowed', 'final_allowed', 'closed_retrain_allowed')):
        raise ValueError('A1_SCOPE_WIDENING')
    if stage == 'head' and not auth['head_fit_allowed']:
        raise ValueError('A1_HEAD_FIT_NOT_GRANTED')
    lock_path = DOC/'SOURCE_CODE_LOCK.json'
    frozen(lock_path)
    lock = json.loads(lock_path.read_text())
    if auth['source_code_lock_sha256'] != digest(lock_path):
        raise ValueError('A1_AUTH_CODE_BINDING')
    for relative, expected in lock['files'].items():
        path = REPO/relative
        frozen(path)
        if digest(path) != expected:
            raise ValueError('A1_CODE_CHANGED:'+relative)
    for path in [ROOT/'kartochki/K843_krug840_A1.md']+[DOC/name for name in SPEC]:
        frozen(path)
    if caller:
        frozen(Path(caller).resolve())
    review_path = REPO/auth['independent_static_review']
    frozen(review_path)
    review = json.loads(review_path.read_text())
    if not (review['scope'] == SCOPE and review['read_allowed'] is True and
            review['source_code_lock_sha256'] == digest(lock_path) and
            review['auth_sha256'] == digest(auth_path)):
        raise ValueError('A1_REVIEW_BINDING')
    keys_path = REPO/auth['keys_verdict']
    frozen(keys_path)
    keys = json.loads(keys_path.read_text())
    if not (keys['passed'] is True and keys['keys_metadata_admitted'] is True and
            keys['source_completeness_admitted'] is True and keys['source_quality_drop'] is False and
            keys['fixed17'] == ['AFLT', 'ALRS', 'HYDR', 'IRAO', 'LKOH', 'LSRG', 'MGNT', 'MOEX',
                               'MTLR', 'MTSS', 'NVTK', 'OGKB', 'PHOR', 'RTKM', 'SBER', 'TATN', 'VTBR'] and
            keys['scope'] == 'S01_CANONICAL_KEYS_AS_STORED_DEV_ONLY' and
            keys['columns'] == ['date', 'ticker'] and keys['endpoints'] == list(ENDS) and
            keys['completeness'] == 'AS_STORED_ONLY' and
            keys['declared_coverage_start'] == '2014-01-01'):
        raise ValueError('A1_CANONICAL_KEY_PURPOSE')
    if keys['true_market_completeness'] or keys['actual_delivery_claim'] or keys['numeric_read_authorized']:
        raise ValueError('A1_KEYS_SCOPE_WIDENING')
    if review['keys_verdict_sha256'] != digest(keys_path):
        raise ValueError('A1_REVIEW_KEYS_BINDING')
    independent_keys_path = REPO/auth['keys_independent_review']
    frozen(independent_keys_path)
    independent_keys = json.loads(independent_keys_path.read_text())
    if not (independent_keys['passed'] and independent_keys['keys_projection_verified'] and
            independent_keys['source_verdict_sha256'] == digest(keys_path) and
            review['keys_independent_review_sha256'] == digest(independent_keys_path)):
        raise ValueError('A1_INDEPENDENT_CANONICAL_KEYS_BINDING')
    identity_path = keys_path.parent/'BYTE_IDENTITY.json'
    frozen(identity_path)
    identity = json.loads(identity_path.read_text())
    if keys['source_identity_receipt_sha256'] != digest(identity_path):
        raise ValueError('A1_SOURCE_IDENTITY_BINDING')
    if identity['source_path'] != keys['source_path'] or identity['source_file_sha256'] != keys['source_file_sha256']:
        raise ValueError('A1_SOURCE_PATH_BINDING')
    for relative, expected in identity['sealed_code_chain_sha256'].items():
        path = REPO/relative
        frozen(path)
        if digest(path) != expected:
            raise ValueError('A1_PATH_RESOLVER_CHAIN_CHANGED')
    native = ROOT/'civil_provider_dev/data/manifest.json'
    frozen(native)
    if review['native_manifest_sha256'] != digest(native):
        raise ValueError('A1_REVIEW_NATIVE_BINDING')
    return dict(scope=SCOPE, endpoints=list(ENDS), auth_sha256=digest(auth_path),
                source_code_lock_sha256=digest(lock_path), keys_verdict_sha256=digest(keys_path),
                source_path=keys['source_path'], source_file_sha256=keys['source_file_sha256'],
                keys_prefixes=keys['prefixes'])


if __name__ == '__main__':
    if sys.argv[1:] != ['--preflight']:
        raise SystemExit('metadata gate only: --preflight')
    preflight()
    print('PASS A1 process gate; no source/model reader imported')
