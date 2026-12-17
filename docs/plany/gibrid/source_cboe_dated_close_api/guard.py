"""NEW DEV model-source permission. Prior value-validation grant is insufficient."""
from pathlib import Path
from dataclasses import dataclass
from hashlib import sha256
import json,re,subprocess
class Stop(ValueError):pass
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[2]
SCOPE='CBOE_CANONICAL_DATED_CLOSE_MODEL_DEV_PAIR_SOURCE_V1';TOKEN=object()
REVIEW=BASE/'source_cboe_dated_close_api_review/validation.json'
OLD_READER=BASE/'source_cboe_dated_close_dev/reader.py'
@dataclass(frozen=True)
class Permit:
    code_digest:str
    grant_sha256:str
    auth_sha256:str
    inputs_sha256:str
    signature_sha256:str
    token:object

def need(ok,reason):
    if not ok:raise Stop(reason)
def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def code_paths():return sorted(list(HERE.glob('*.py'))+list(OLD_READER.parent.glob('*.py')))
def code_digest():return sha256(json.dumps({str(p.relative_to(BASE)):sha(p) for p in code_paths()},sort_keys=True).encode()).hexdigest()
def frozen(p,commit):
    r=subprocess.run(['git','show',commit+':'+p.relative_to(ROOT).as_posix()],cwd=ROOT,capture_output=True)
    need(r.returncode==0 and r.stdout==p.read_bytes(),'STOP_UNCOMMITTED_SOURCE_API_INPUT')
def authorize(path):
    auth=HERE/'MODEL_READ_AUTH.json';cap=json.loads(auth.read_text())
    need(cap.get('model_DEV_source_allowed') is True,'STOP_MODEL_DEV_SOURCE_NOT_AUTHORIZED')
    need(cap.get('scope')==SCOPE and cap.get('prefix')==['2014-01-01','2018-12-31'],'STOP_MODEL_AUTH_SCOPE')
    for flag in ('source_model_fit_allowed','final_read_authorized','log_ratio_authorized','model_parameters_allowed'):
        need(cap.get(flag) is False,'STOP_MODEL_AUTH_CAPABILITY:'+flag)
    target=HERE/'ROOT_MODEL_DEV_SOURCE_GRANT.json'
    need(path is not None and not target.is_symlink() and Path(path).resolve()==target,'STOP_EXACT_NEW_MODEL_DEV_GRANT')
    frozen(target,'HEAD');g=json.loads(target.read_text());inputs=HERE/'INPUTS.json';info=json.loads(inputs.read_text())
    expected=dict(scope=SCOPE,model_DEV_source_values_authorized=True,network_collection_authorized=False,model_run_authorized=False,
        final_read_authorized=False,log_ratio_authorized=False,model_parameters_allowed=False,code_digest=code_digest(),
        authorization_sha256=sha(auth),inputs_sha256=sha(inputs),review_sha256=sha(REVIEW),
        field='CLOSE',series=['VIX','VIX3M'],prefix_start='2014-01-01',prefix_end='2018-12-31',query_start='2014-01-01',query_end='2018-12-31')
    for key,value in expected.items():need(type(g.get(key)) is type(value) and g[key]==value,'STOP_MODEL_DEV_GRANT:'+key)
    commit=g.get('root_commit');need(isinstance(commit,str) and re.fullmatch('[a-f0-9]{40}',commit) is not None,'STOP_ROOT_COMMIT')
    need(subprocess.run(['git','merge-base','--is-ancestor',commit,'HEAD'],cwd=ROOT,capture_output=True).returncode==0,'STOP_ROOT_ANCESTOR')
    refs=[ROOT/info[k] for k in ('upstream_inputs','source_validation','independent_numeric_validation')]+[ROOT/r['metadata_record'] for r in info['source_records']]
    for p in code_paths()+[HERE/'PLAN.md',auth,inputs,REVIEW]+refs:frozen(p,commit)
    for key in ('upstream_inputs','source_validation','independent_numeric_validation'):need(sha(ROOT/info[key])==info[key+'_sha256'],'STOP_NUMERIC_VALIDATION_METADATA_SHA')
    s=json.loads((ROOT/info['independent_numeric_validation']).read_text());v=json.loads((ROOT/info['source_validation']).read_text())
    need(s.get('passed') is True and s.get('actual_DEV_CLOSE_only_verified') is True,'STOP_INDEPENDENT_CLOSE_VALIDATION')
    need(s.get('scope')=='CBOE_CANONICAL_DATED_CLOSE_REPLAY_V1' and s.get('prefix')==['2014-01-01','2018-12-31'],'STOP_NUMERIC_PREFIX')
    need(s['source_result_sha256']==info['source_validation_sha256'] and s['inputs_sha256']==info['upstream_inputs_sha256'],'STOP_NUMERIC_SIGNATURE_BINDING')
    need(s['source_body_sha256']=={r['series']:r['body_sha256'] for r in info['source_records']},'STOP_VALIDATED_SNAPSHOT_VERSIONS')
    for flag in ('other_OHLC_decoded','pre2014_or_post2018_CLOSE_decoded','log_or_ratio_computed','model_run_authorized','source_model_admission','final_admission'):need(s.get(flag) is False,'STOP_VALIDATION_SCOPE:'+flag)
    old_digest=sha256(json.dumps({p.name:sha(p) for p in sorted(OLD_READER.parent.glob('*.py'))},sort_keys=True).encode()).hexdigest()
    need(v.get('code_digest')==old_digest,'STOP_VALIDATED_PARSER_CODE_VERSION')
    need(v.get('source_validation_completed') is True and v.get('receipt_or_first_print_certified') is False and v.get('canonical_EOD_may_revise') is True,'STOP_CANONICAL_METADATA_CAVEATS')
    review=json.loads(REVIEW.read_text());need(review.get('passed') is True and review.get('preparation_only') is True and review.get('code_digest')==code_digest(),'STOP_SOURCE_API_REVIEW')
    need(review.get('model_DEV_source_allowed') is False,'STOP_PREPARATION_NOT_MODEL_GRANT')
    return Permit(code_digest(),sha(target),sha(auth),sha(inputs),info['independent_numeric_validation_sha256'],TOKEN),info

def require(p):
    need(isinstance(p,Permit) and p.token is TOKEN,'STOP_MODEL_SOURCE_PERMIT')
    need(p.code_digest==code_digest() and p.grant_sha256==sha(HERE/'ROOT_MODEL_DEV_SOURCE_GRANT.json') and p.auth_sha256==sha(HERE/'MODEL_READ_AUTH.json') and p.inputs_sha256==sha(HERE/'INPUTS.json'),'STOP_STALE_SOURCE_API_PERMISSION')
    info=json.loads((HERE/'INPUTS.json').read_text());need(p.signature_sha256==sha(ROOT/info['independent_numeric_validation']),'STOP_NUMERIC_SIGNATURE_CHANGED')
