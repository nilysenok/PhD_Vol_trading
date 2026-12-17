"""DEV-only metadata preflight; rejects before runtime/model/source imports."""
from pathlib import Path
from dataclasses import dataclass
from hashlib import sha256
import json,subprocess
DOC=Path(__file__).resolve().parent;ROOT=DOC.parents[3]
EXPECTED_ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_gibrid')
ENDS=(('full','2016-12-31',2016),('T2019','2018-12-31',2018))
SCOPE='PRODUCTION_DATED_ROUTER_DEV_PARITY_ONLY'
TOKEN=object()
class Stop(ValueError):pass
@dataclass(frozen=True)
class Permit:
    scope:str
    lock_sha256:str
    token:object

def digest(p):return sha256(Path(p).read_bytes()).hexdigest()
def frozen(p,commit='HEAD'):
    rel=p.relative_to(ROOT).as_posix()
    r=subprocess.run(['git','show',commit+':'+rel],cwd=ROOT,capture_output=True)
    if r.returncode or r.stdout!=p.read_bytes():raise Stop('STOP_UNCOMMITTED_CODE_OR_PURPOSE:'+rel)
def expected_keys():
    return {f'{tag}_{b}_{h}' for tag,_,year in ENDS for b in
        [f'{y}Q{q}' for y in range(2015,year) for q in (1,2,3,4)]+[str(year)] for h in (1,5,22)}
def preflight():
    if ROOT.resolve()!=EXPECTED_ROOT:raise Stop('STOP_WORKTREE')
    if subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()!='gl3-v-gibrid':raise Stop('STOP_BRANCH')
    auth=json.loads((DOC/'READ_AUTH.json').read_text())
    if auth.get('scope')!=SCOPE or auth.get('read_allowed') is not True:raise Stop('STOP_DEV_READ_NOT_AUTHORIZED')
    frozen(DOC/'READ_AUTH.json')
    if auth.get('endpoints')!=[e[1] for e in ENDS] or auth.get('availability_policy')!='DATED_DAILYBAR_REPLAY_V1':raise Stop('STOP_ENDPOINT_OR_CLOCK_SCOPE')
    if any(auth.get(k) is not False for k in ('metrics_allowed','final_panels_allowed','oracle_as_input_allowed')):raise Stop('STOP_FORBIDDEN_CAPABILITY')
    if auth.get('source_helper')!='models_v2.gl3v.gibrid.screen591.source':raise Stop('STOP_SOURCE_HELPER')
    lock_path=DOC/'SOURCE_CODE_LOCK.json';frozen(lock_path);lock=json.loads(lock_path.read_text())
    for key in ('files','sealed_dependencies'):
        for rel,expected in lock[key].items():
            p=ROOT/rel
            if digest(p)!=expected:raise Stop('STOP_CODE_HASH:'+rel)
            frozen(p)
    if lock['scope']!=SCOPE or lock['availability_policy']!=auth['availability_policy']:raise Stop('STOP_LOCK_SCOPE')
    from .coverage import verify as coverage_verify
    coverage_path,coverage_proof,coverage_signature=coverage_verify()
    review=ROOT/auth['independent_verdict'];verdict=json.loads(review.read_text());frozen(review)
    if verdict.get('scope')!=SCOPE or verdict.get('source_code_review_passed') is not True or verdict.get('read_allowed') is not True:raise Stop('STOP_INDEPENDENT_SOURCE_PURPOSE')
    for k,p in [('authorization_sha256',DOC/'READ_AUTH.json'),('source_code_lock_sha256',lock_path),('coverage_sha256',coverage_path),('coverage_proof_sha256',coverage_proof),('coverage_signature_sha256',coverage_signature)]:
        if verdict.get(k)!=digest(p):raise Stop('STOP_SOURCE_PURPOSE_BINDING')
    grant_path=DOC/'ROOT_DEV_GRANT.json';grant=json.loads(grant_path.read_text());frozen(grant_path)
    expected=dict(scope=SCOPE,read_allowed=True,authorization_sha256=digest(DOC/'READ_AUTH.json'),
        source_code_lock_sha256=digest(lock_path),independent_review_sha256=digest(review),coverage_sha256=digest(coverage_path),coverage_proof_sha256=digest(coverage_proof),coverage_signature_sha256=digest(coverage_signature),
        metrics_allowed=False,final_panels_allowed=False,oracle_as_input_allowed=False)
    if any(type(grant.get(k)) is not type(v) or grant[k]!=v for k,v in expected.items()):raise Stop('STOP_ROOT_DEV_GRANT')
    commit=grant.get('root_commit')
    if not isinstance(commit,str) or len(commit)!=40 or subprocess.run(['git','merge-base','--is-ancestor',commit,'HEAD'],cwd=ROOT,capture_output=True).returncode:raise Stop('STOP_ROOT_COMMIT')
    for p in (lock_path,DOC/'READ_AUTH.json',review,coverage_path,coverage_proof,coverage_signature):frozen(p,commit)
    return Permit(SCOPE,digest(lock_path),TOKEN)
def require(p):
    if not isinstance(p,Permit) or p.token is not TOKEN:raise Stop('STOP_MISSING_PURPOSE_PERMIT')
    current=preflight()
    if p.scope!=current.scope or p.lock_sha256!=current.lock_sha256:raise Stop('STOP_STALE_PURPOSE_PERMIT')
