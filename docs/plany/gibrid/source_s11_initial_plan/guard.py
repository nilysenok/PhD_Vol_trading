"""S11 source-only authority before network/body readers; default is closed."""
from hashlib import sha256
from pathlib import Path
import json
import subprocess

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[3]
SCOPE='S11_INITIAL_ANNUAL_PLAN_AS_RECORDED'


def need(ok,reason):
    if not ok: raise ValueError('STOP_S11_'+reason)


def digest(path):return sha256(Path(path).read_bytes()).hexdigest()


def frozen(path):
    path=Path(path).resolve();relative=str(path.relative_to(REPO))
    need(subprocess.check_output(['git','show','HEAD:'+relative],cwd=REPO)==path.read_bytes(),'UNCOMMITTED:'+relative)


def universe():
    value=json.loads((HERE/'UNIVERSE.json').read_text());rows=value['documents']
    need(value['scope']==SCOPE and value['host']=='www.federalreserve.gov','UNIVERSE_SCOPE')
    need(len(rows)==6 and [r['plan_year'] for r in rows]==list(range(2014,2020)),'EXACT_SIX_YEARS')
    need(len({r['url'] for r in rows})==6 and all(r['url'].startswith('https://www.federalreserve.gov/newsevents/pressreleases/') for r in rows),'URLS')
    return value


def authorize(caller=None):
    path=HERE/'AUTH.json';auth=json.loads(path.read_text())
    need(auth['scope']==SCOPE and auth['read_allowed'] is True and auth['network_allowed'] is True,'NOT_GRANTED')
    need(auth['max_GET']==6 and auth['max_body_bytes']==1000000 and auth['max_total_bytes']==6000000,'BOUNDS')
    need(all(auth[k] is False for k in ('redirects_allowed','retries_allowed','source_admission',
        'model_features_allowed','price_RV_Y_allowed')),'SCOPE_WIDENING')
    need(Path(subprocess.check_output(['git','rev-parse','--show-toplevel'],cwd=REPO,text=True).strip()).resolve()==REPO,'WORKTREE')
    need(subprocess.check_output(['git','branch','--show-current'],cwd=REPO,text=True).strip()=='gl3-v-gibrid','BRANCH')
    lock_path=HERE/'SOURCE_CODE_LOCK.json';frozen(path);frozen(lock_path)
    lock=json.loads(lock_path.read_text())
    need(lock['scope']==SCOPE and digest(lock_path)==auth['code_lock_sha256'],'CODE_LOCK')
    mandatory={'PLAN.md','CONTRACT.md','UNIVERSE.json','.gitignore','guard.py','collector.py',
        'transport.py','parser.py','text.py','toy.py'}
    need({str((HERE/n).relative_to(REPO)) for n in mandatory}<=set(lock['files']),'CODE_CLOSURE')
    for relative,expected in lock['files'].items():
        target=REPO/relative;frozen(target);need(digest(target)==expected,'CODE_CHANGED:'+relative)
    if caller:need(str(Path(caller).resolve().relative_to(REPO)) in lock['files'],'CALLER')
    grant_path=HERE/auth['root_grant_path'];frozen(grant_path);grant=json.loads(grant_path.read_text())
    need(grant['scope']==SCOPE and grant['root_approved'] is True and grant['source_collection_allowed'] is True,'ROOT_GRANT')
    need(grant['auth_sha256']==digest(path) and grant['code_lock_sha256']==digest(lock_path) and
         grant['universe_sha256']==digest(HERE/'UNIVERSE.json'),'ROOT_BINDING')
    review_path=REPO/grant['independent_code_review'];frozen(review_path)
    review=json.loads(review_path.read_text())
    need(digest(review_path)==grant['independent_code_review_sha256'] and review['code_review_passed'] is True and
         review['scope']==SCOPE and review['source_code_lock_sha256']==digest(lock_path),'CODE_REVIEW')
    value=universe()
    return dict(scope=SCOPE,auth_sha256=digest(path),code_lock_sha256=digest(lock_path),
        root_grant_sha256=digest(grant_path),universe_sha256=digest(HERE/'UNIVERSE.json'),documents=value['documents'])
