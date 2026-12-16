"""Metadata-only authorization before any own-LJ historical module import."""
from pathlib import Path
from hashlib import sha256
import json
import subprocess

REPO=Path(__file__).resolve().parents[3]
DOC=REPO/'docs/plany/gibrid/own_lj_dev'
ENDS=(('full','2016-12-31',2016),('T2019','2018-12-31',2018))


def git(*args):
    return subprocess.check_output(['git',*args],cwd=REPO)


def committed(path):
    relative=str(path.relative_to(REPO))
    if git('show','HEAD:'+relative)!=path.read_bytes():raise ValueError('uncommitted '+relative)


def preflight(check=False):
    if git('branch','--show-current').decode().strip()!='gl3-v-gibrid':
        raise ValueError('worktree branch')
    if Path(git('rev-parse','--show-toplevel').decode().strip()).resolve()!=REPO:
        raise ValueError('worktree root')
    lock_path=DOC/'SOURCE_CODE_LOCK.json'
    auth_path=DOC/'READ_AUTH.json'
    for path in (lock_path,auth_path,DOC/'PASPORT.md'):committed(path)
    lock=json.loads(lock_path.read_text())
    for row in lock:
        path=REPO/row['path']
        if path.suffix not in ('.py','.md','.csv','.json'):raise ValueError('lock type')
        if sha256(path.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('code lock '+str(path))
        committed(path)
    auth=json.loads(auth_path.read_text())
    if auth['scope']!='OWN_LJ_DEV_REPLAY_ONLY' or auth['endpoints']!=['2016-12-31','2018-12-31']:
        raise ValueError('scope')
    if auth['metrics_allowed'] or auth['final_panels_allowed'] or auth['oracle_as_input_allowed']:
        raise ValueError('scope widening')
    if not auth['read_allowed']:raise ValueError('historical read awaits independent review/root seal')
    review=REPO/auth['independent_verdict']
    committed(review)
    verdict=json.loads(review.read_text())
    if verdict.get('scope')!='OWN_LJ_DEV_REPLAY_ONLY' or verdict.get('read_allowed') is not True:
        raise ValueError('independent source-code review')
    if verdict.get('source_code_lock_sha256')!=sha256(lock_path.read_bytes()).hexdigest():
        raise ValueError('independent review covers different source code')
    if verdict.get('endpoints')!=auth['endpoints']:
        raise ValueError('independent review endpoint scope')
    data=DOC/'data'
    if check:
        if not (data/'manifest.json').is_file():raise ValueError('no sealed replay to check')
    elif data.exists() and any(data.iterdir()):raise FileExistsError('preserve prior replay attempt')
    commit=git('rev-parse','HEAD').decode().strip()
    if check:
        commit=json.loads((data/'manifest.json').read_text())['seal']['commit']
        if git('show',commit+':'+str(lock_path.relative_to(REPO)))!=lock_path.read_bytes():
            raise ValueError('recorded code commit differs')
        if git('show',commit+':'+str(auth_path.relative_to(REPO)))!=auth_path.read_bytes():
            raise ValueError('recorded authorization commit differs')
    return dict(code_lock_sha256=sha256(lock_path.read_bytes()).hexdigest(),
                auth_sha256=sha256(auth_path.read_bytes()).hexdigest(),commit=commit)
