"""Explicit committed two-artifact metadata grant before dataset HTTP."""
from pathlib import Path
from hashlib import sha256
import json,re,subprocess
from .contract import need,SERIES,url,BODY_CAP,TOTAL_CAP
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;REPO=BASE.parents[2]
REVIEW=BASE/'source_cboe_dated_close_pilot_review/validation.json'
SCOPE_DECISION=BASE/'source_cboe_dated_close_review/DECISION.json'
SOURCE_CONTRACT=BASE/'source_cboe_dated_close/DOC_CONTRACT.md'
SCOPE='CBOE_CANONICAL_DATED_CLOSE_METADATA_PILOT_ONLY'


def sha(path):return sha256(Path(path).read_bytes()).hexdigest()
def code_paths():return sorted(HERE.glob('*.py'))
def code_digest():return sha256(json.dumps({p.name:sha(p) for p in code_paths()},sort_keys=True).encode()).hexdigest()
def sealed_paths():return code_paths()+[HERE/x for x in ('PLAN.md','DISCOVERY.md','DISCOVERY.json','EXPOSURE_NOTE.md','.gitignore')]+[REVIEW,SCOPE_DECISION,SOURCE_CONTRACT]


def authorize(path):
    need(path is not None and Path(path).exists(),'explicit canonical-close pilot root grant required')
    expected_path=HERE/'ROOT_NETWORK_GRANT.json'
    need(not expected_path.is_symlink() and Path(path).resolve()==expected_path,'exact root-grant path')
    sealed=subprocess.run(['git','show','HEAD:'+expected_path.relative_to(REPO).as_posix()],cwd=REPO,capture_output=True)
    need(sealed.returncode==0 and sealed.stdout==expected_path.read_bytes(),'root grant not committed byte-equal HEAD')
    grant=json.loads(expected_path.read_text());expected=dict(scope=SCOPE,network_collection_authorized=True,
        source_numeric_parsing_authorized=False,source_model_admission=False,predictor_admission=False,
        code_digest=code_digest(),review_sha256=sha(REVIEW),discovery_sha256=sha(HERE/'DISCOVERY.json'),
        scope_decision_sha256=sha(SCOPE_DECISION),maximum_requests=2,body_cap_per_artifact=BODY_CAP,
        maximum_observed_body_bytes=TOTAL_CAP,workers=2,timeout_seconds=30,automatic_retry=False,
        prefix_start='2014-01-01',prefix_end='2018-12-31')
    for key,value in expected.items():need(type(grant.get(key)) is type(value) and grant[key]==value,'pilot grant '+key)
    need(grant.get('artifact_urls')=={s:url(s) for s in SERIES},'exact official artifact pair')
    commit=grant.get('root_commit');need(isinstance(commit,str) and re.fullmatch('[a-f0-9]{40}',commit) is not None,'root_commit')
    args=dict(cwd=REPO,capture_output=True)
    need(subprocess.run(['git','merge-base','--is-ancestor',commit,'HEAD'],**args).returncode==0,'root_commit ancestor')
    for file in sealed_paths():
        result=subprocess.run(['git','show',commit+':'+file.relative_to(REPO).as_posix()],**args)
        need(result.returncode==0 and result.stdout==file.read_bytes(),'sealed pilot input drift')
    reviewed=json.loads(REVIEW.read_text());decision=json.loads(SCOPE_DECISION.read_text())
    need(reviewed.get('passed') is True and reviewed.get('preparation_only') is True,'independent pilot preparation')
    need(reviewed.get('network_collection_authorized') is False and reviewed.get('code_digest')==code_digest(),'review scope/code')
    need(decision.get('conditional_scope_accepted') is True and decision.get('scope')=='CBOE_CANONICAL_DATED_CLOSE_REPLAY_V1','separate conditional scope accepted')
    discovered=json.loads((HERE/'DISCOVERY.json').read_text())
    need({r['series']:r['url'] for r in discovered['artifacts']}=={s:url(s) for s in SERIES},'documentary artifact identity')
    return grant
