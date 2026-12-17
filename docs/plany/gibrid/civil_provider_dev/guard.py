"""Metadata-only purpose guard. No source or model imports."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess

DOC = Path(__file__).resolve().parent
ROOT = DOC.parents[3]
EXPECTED_ROOT = Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_gibrid')
ENDS = (('full', '2016-12-31', 2016), ('T2019', '2018-12-31', 2018))
TOKEN = object()


class Stop(ValueError):
    pass


@dataclass(frozen=True)
class Permit:
    scope: str
    seal_sha256: str
    token: object


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def frozen(path):
    relative = str(path.relative_to(ROOT))
    data = subprocess.check_output(['git', 'show', 'HEAD:' + relative], cwd=ROOT, stderr=subprocess.DEVNULL)
    if data != path.read_bytes():
        raise Stop('STOP_UNCOMMITTED_PURPOSE_ARTIFACT:' + relative)


def expected_keys():
    return {f'{tag}_{block}_{h}' for tag, _, year in ENDS
            for block in ([f'{y}Q{q}' for y in range(2015, year) for q in (1, 2, 3, 4)] + [str(year)])
            for h in (1, 5, 22)}


def preflight():
    if ROOT.resolve() != EXPECTED_ROOT:
        raise Stop('STOP_WORKTREE')
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT, text=True).strip()
    if branch != 'gl3-v-gibrid':
        raise Stop('STOP_BRANCH')
    auth = json.loads((DOC / 'READ_AUTH.json').read_text())
    if auth['scope'] != 'CIVIL_OWN_LJ_DEV_PARITY_ONLY':
        raise Stop('STOP_PURPOSE_SCOPE')
    if not auth['read_allowed']:
        raise Stop('STOP_CIVIL_DEV_READ_NOT_AUTHORIZED')
    frozen(DOC / 'READ_AUTH.json')  # Reject local flag changes before trusting any declared path.
    if auth['endpoints'] != [item[1] for item in ENDS] or auth['availability_kind'] != 'SIMULATED_REPLAY_CONTRACT':
        raise Stop('STOP_DEV_ENDPOINT_OR_CLOCK_SCOPE')
    if any(auth[k] for k in ('metrics_allowed', 'final_panels_allowed', 'oracle_as_input_allowed')):
        raise Stop('STOP_FORBIDDEN_CAPABILITY')
    lock_path = DOC / 'SOURCE_CODE_LOCK.json'
    frozen(lock_path)
    lock = json.loads(lock_path.read_text())
    for relative, expected in lock['files'].items():
        path = ROOT / relative
        if digest(path) != expected:
            raise Stop('STOP_SOURCE_CODE_HASH:' + relative)
        frozen(path)
    for relative, expected in lock['sealed_dependencies'].items():
        if digest(ROOT / relative) != expected:
            raise Stop('STOP_SEALED_DEPENDENCY_CHANGED:' + relative)
    own = ROOT / 'docs/plany/gibrid/own_lj_dev/SOURCE_CODE_LOCK.json'
    old = json.loads(own.read_text())
    if not isinstance(old, list) or len(old) != 52:
        raise Stop('STOP_OWN_DEV52_SCHEMA')
    for item in old:
        if digest(ROOT / item['path']) != item['sha256']:
            raise Stop('STOP_OWN_DEV52_CHANGED:' + item['path'])
    review_path = ROOT / auth['independent_verdict']
    verdict = json.loads(review_path.read_text())
    if not verdict['source_code_review_passed'] or not verdict['read_allowed']:
        raise Stop('STOP_INDEPENDENT_PURPOSE_REVIEW')
    if verdict['scope'] != auth['scope'] or verdict['endpoints'] != auth['endpoints']:
        raise Stop('STOP_REVIEW_SCOPE')
    if verdict.get('authorization_sha256') != digest(DOC / 'READ_AUTH.json'):
        raise Stop('STOP_REVIEW_AUTHORIZATION_BINDING')
    if verdict['availability_kind'] != auth['availability_kind'] or verdict['source_code_lock_sha256'] != digest(lock_path):
        raise Stop('STOP_REVIEW_BINDING')
    for path in (lock_path, DOC / 'READ_AUTH.json', review_path):
        frozen(path)
    return Permit(auth['scope'], digest(lock_path), TOKEN)


def require(permit):
    if not isinstance(permit, Permit) or permit.token is not TOKEN:
        raise Stop('STOP_MISSING_PURPOSE_PERMIT')
    current = preflight()  # No cached/forged permit survives revoked or changed authorization.
    if current.seal_sha256 != permit.seal_sha256:
        raise Stop('STOP_STALE_PURPOSE_PERMIT')
