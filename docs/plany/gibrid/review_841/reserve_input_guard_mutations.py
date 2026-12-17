"""Independent fake-metadata tests of real options_guard841; no numerical IO."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import copy,json
from models_v2.gl3v.gibrid import options_guard841 as G,options_lineage841 as L
from docs.plany.gibrid.source_cboe_dated_close_api import guard as S

def check():
    auth=dict(scope=G.SCOPE,input_read_allowed=True,endpoints=['2016-12-31','2018-12-31'],source_log_features_allowed=True,past_native_features_allowed=True,source_availability='CBOE_CANONICAL_DATED_CLOSE_REPLAY_V1',raw_availability='DATED_AS_STORED_CONDITIONAL_REPLAY',source_code_lock_sha256='lock',numerical_freeze_sha256='freeze',independent_actual_review='fake_review',lineage_identity_sha256='lineage',source_api_grant_sha256='api')
    flags=('current_Y_allowed','head_fit_allowed','quality_allowed','significance_allowed','final_allowed','test2019_allowed','OOS_allowed','closed_retrain_allowed')
    auth.update({k:False for k in flags})
    lock=dict(scope=G.SCOPE,files={'fake_caller.py':'code'})
    freeze=dict(root_approved=True,round=841,files_sha256={'fake_spec.md':'spec'})
    review=dict(scope=G.SCOPE,read_allowed=True,input_auth_sha256='auth',source_code_lock_sha256='lock',numerical_freeze_sha256='freeze',lineage_identity_sha256='lineage',source_api_grant_sha256='api')
    lineage=dict(source_path='synthetic_raw',source_file_sha256='rawhash',keys_prefixes=['synthetic'],fixed17=list(range(17)))
    original={'auth':auth,'lock':lock,'freeze':freeze,'review':review,'lineage':lineage}
    paths={G.AUTH:'auth',G.DOC/'SOURCE_CODE_LOCK.json':'lock',G.DOC/'NUMERICAL_FREEZE.json':'freeze',G.REPO/'fake_review':'review',L.IDENTITY:'lineage'}
    calls=[]
    def scenario(kind=None,field=None,value=None,bad_digest=None,bad_frozen=None,branch='gl3-v-gibrid',api='api',caller=None):
        docs=copy.deepcopy(original)
        if kind:docs[kind][field]=value
        def read(p,*args,**kwargs):
            if p not in paths:raise AssertionError('unexpected metadata read:'+str(p))
            return json.dumps(docs[paths[p]])
        def digest(p):
            if p==bad_digest:return 'changed'
            if p in paths:return paths[p]
            return 'spec' if p==G.REPO/'fake_spec.md' else 'code'
        def frozen(p):
            calls.append(p)
            if p==bad_frozen:raise ValueError('synthetic uncommitted metadata')
        def git(command,**kwargs):
            assert command[:2] in (['git','rev-parse'],['git','branch'])
            return str(G.REPO)+'\n' if command[1]=='rev-parse' else branch+'\n'
        with patch.object(Path,'read_text',read),patch.object(G,'digest',digest),patch.object(G,'frozen',frozen),patch.object(G.subprocess,'check_output',git),patch.object(L,'snapshot',return_value=lineage),patch.object(S,'authorize',return_value=(SimpleNamespace(grant_sha256=api),{})):
            return G.preflight(caller)
    permit=scenario(caller=G.REPO/'fake_caller.py');assert permit['source_file_sha256']=='rawhash';count=0
    cases=[('auth','scope','FINAL'),('auth','input_read_allowed',False),('auth','endpoints',['2019-12-31']),('auth','source_log_features_allowed',False),('auth','past_native_features_allowed',False),('auth','source_availability','STRICT_PIT'),('auth','raw_availability','REAL_DELIVERY'),('review','read_allowed',False),('review','input_auth_sha256','changed'),('review','lineage_identity_sha256','changed'),('review','source_api_grant_sha256','changed'),('lock','scope','OTHER'),('freeze','root_approved',False),('freeze','round',842)]+[('auth',k,True) for k in flags]
    for kind,field,value in cases:
        try:scenario(kind,field,value)
        except ValueError:count+=1
        else:raise AssertionError('unsafe scope accepted:'+kind+':'+field)
    for p in set(calls):
        try:scenario(bad_frozen=p,caller=G.REPO/'fake_caller.py')
        except ValueError:count+=1
        else:raise AssertionError('uncommitted metadata accepted:'+str(p))
    for kwargs in [dict(api='different'),dict(branch='main'),dict(caller=G.REPO/'unknown.py'),dict(bad_digest=G.REPO/'fake_caller.py'),dict(bad_digest=G.REPO/'fake_spec.md')]:
        try:scenario(**kwargs)
        except ValueError:count+=1
        else:raise AssertionError('unsafe guard binding accepted')
    return dict(passed=True,negative_mutations=count,actual_metadata_fixture_only=True,actual_arrays=0,source_API_value_loads=0,JSONL_rows=0)
if __name__=='__main__':print(check())
