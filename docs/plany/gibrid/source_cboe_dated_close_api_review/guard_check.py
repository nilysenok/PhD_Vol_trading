"""Independent fake-git API capability guards; no source bodies loaded."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json,subprocess
from ..source_cboe_dated_close_api import guard as G
from ..source_cboe_dated_close_api.core import Stop

def denied(fn):
    try:fn()
    except Stop:return
    raise AssertionError('unsafe model-source grant accepted')

def check():
    actual=json.loads((G.HERE/'MODEL_READ_AUTH.json').read_text());assert actual['model_DEV_source_allowed'] is False
    denied(lambda:G.authorize(None))
    review=dict(passed=True,preparation_only=True,model_DEV_source_allowed=False,code_digest=G.code_digest());target=G.HERE/'ROOT_MODEL_DEV_SOURCE_GRANT.json'
    original_bytes=Path.read_bytes;original_text=Path.read_text
    def scenario(mutate=None,bad=None,ancestor=True,selected=target,auth_mutate=None):
        auth={**actual,'model_DEV_source_allowed':True};auth.update(auth_mutate or {});blob=json.dumps(review).encode()
        def bytes_(p):
            if p==G.REVIEW:return blob
            if p==G.HERE/'MODEL_READ_AUTH.json':return json.dumps(auth).encode()
            if p==target:return json.dumps(grant).encode()
            return original_bytes(p)
        def text(p,*args,**kwargs):return bytes_(p).decode() if p in (G.REVIEW,target,G.HERE/'MODEL_READ_AUTH.json') else original_text(p,*args,**kwargs)
        with patch.object(Path,'read_bytes',bytes_),patch.object(Path,'read_text',text):
            grant=dict(scope=G.SCOPE,model_DEV_source_values_authorized=True,network_collection_authorized=False,model_run_authorized=False,final_read_authorized=False,log_ratio_authorized=False,model_parameters_allowed=False,code_digest=G.code_digest(),authorization_sha256=G.sha(G.HERE/'MODEL_READ_AUTH.json'),inputs_sha256=G.sha(G.HERE/'INPUTS.json'),review_sha256=G.sha(G.REVIEW),field='CLOSE',series=['VIX','VIX3M'],prefix_start='2014-01-01',prefix_end='2018-12-31',query_start='2014-01-01',query_end='2018-12-31',root_commit='a'*40)
            if mutate:grant.update(mutate)
            def git(args,**kwargs):
                if args[1]=='merge-base':return SimpleNamespace(returncode=0 if ancestor else 1,stdout=b'')
                p=G.ROOT/args[2].split(':',1)[1];return SimpleNamespace(returncode=0,stdout=b'CHANGED' if p==bad else bytes_(p))
            with patch.object(subprocess,'run',git):return G.authorize(selected)
    permit,info=scenario()
    refs=[G.ROOT/info[k] for k in ('upstream_inputs','source_validation','independent_numeric_validation')]+[G.ROOT/r['metadata_record'] for r in info['source_records']]
    files=G.code_paths()+[G.HERE/'PLAN.md',G.HERE/'MODEL_READ_AUTH.json',G.HERE/'INPUTS.json',G.REVIEW,target]+refs
    for p in files:denied(lambda p=p:scenario(bad=p))
    cases=[('model_DEV_source_values_authorized',False),('network_collection_authorized',True),('model_run_authorized',True),('final_read_authorized',True),('log_ratio_authorized',True),('model_parameters_allowed',True),('field','OPEN'),('prefix_end','2019-12-31'),('query_end','2025-12-31'),('series',['VIX','OTHER']),('root_commit','BAD')]
    for key,value in cases:denied(lambda key=key,value=value:scenario({key:value}))
    denied(lambda:scenario(ancestor=False));denied(lambda:scenario(selected=G.BASE/'source_cboe_dated_close_dev/ROOT_DEV_VALUE_GRANT.json'))
    for key,value in [('scope','OTHER'),('prefix',['2014-01-01','2019-12-31']),('source_model_fit_allowed',True),('final_read_authorized',True),('log_ratio_authorized',True),('model_parameters_allowed',True)]:
        denied(lambda key=key,value=value:scenario(auth_mutate={key:value}))
    denied(lambda:G.require(None))
    return dict(passed=True,sealed_paths_tested=len(files),capability_mutations=len(cases),prior_numeric_grant_denied=True,network_calls=0,actual_source_reads=0)
