"""A new committed CLOSE-only DEV grant; no network/model authority."""
from pathlib import Path
from hashlib import sha256
import json,re,subprocess
from .reader import need
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;REPO=BASE.parents[2]
REVIEW=BASE/'source_cboe_dated_close_dev_review/validation.json'
SCOPE='CBOE_CANONICAL_DATED_CLOSE_DEV_VALUE_VALIDATION_ONLY'


def sha(path):return sha256(Path(path).read_bytes()).hexdigest()
def code_paths():return sorted(HERE.glob('*.py'))
def code_digest():return sha256(json.dumps({p.name:sha(p) for p in code_paths()},sort_keys=True).encode()).hexdigest()
def sealed_paths():
    info=json.loads((HERE/'INPUTS.json').read_text())
    refs=[REPO/info[k] for k in ('metadata_audit','pilot_run_result','discovery','scope_decision')]
    refs += [REPO/r['metadata_record'] for r in info['source_records']]
    return code_paths()+[HERE/'PLAN.md',HERE/'INPUTS.json',REVIEW]+refs


def authorize(path):
    need(path is not None and Path(path).exists(),'explicit DEV source-value root grant required')
    expected_path=HERE/'ROOT_DEV_VALUE_GRANT.json'
    need(not expected_path.is_symlink() and Path(path).resolve()==expected_path,'exact DEV grant path')
    args=dict(cwd=REPO,capture_output=True)
    committed=subprocess.run(['git','show','HEAD:'+expected_path.relative_to(REPO).as_posix()],**args)
    need(committed.returncode==0 and committed.stdout==expected_path.read_bytes(),'DEV grant not committed byte-equal HEAD')
    grant=json.loads(expected_path.read_text());expected=dict(scope=SCOPE,DEV_CLOSE_validation_authorized=True,
        network_collection_authorized=False,source_model_admission=False,predictor_admission=False,
        code_digest=code_digest(),review_sha256=sha(REVIEW),inputs_sha256=sha(HERE/'INPUTS.json'),
        field='CLOSE',series=['VIX','VIX3M'],prefix_start='2014-01-01',prefix_end='2018-12-31')
    for key,value in expected.items():need(type(grant.get(key)) is type(value) and grant[key]==value,'DEV grant '+key)
    commit=grant.get('root_commit');need(isinstance(commit,str) and re.fullmatch('[a-f0-9]{40}',commit) is not None,'root_commit')
    need(subprocess.run(['git','merge-base','--is-ancestor',commit,'HEAD'],**args).returncode==0,'root_commit ancestor')
    for p in sealed_paths():
        r=subprocess.run(['git','show',commit+':'+p.relative_to(REPO).as_posix()],**args)
        need(r.returncode==0 and r.stdout==p.read_bytes(),'sealed DEV source input drift')
    review=json.loads(REVIEW.read_text())
    need(review.get('passed') is True and review.get('preparation_only') is True and review.get('code_digest')==code_digest(),'independent DEV source preparation')
    need(review.get('actual_CLOSE_numeric_authorized') is False,'review not runtime numerical grant')
    return grant
