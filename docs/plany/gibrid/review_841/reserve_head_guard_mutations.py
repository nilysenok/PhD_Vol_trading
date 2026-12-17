"""Independent fake metadata mutations of real HEAD841 guard; no packets read."""
from pathlib import Path
from unittest.mock import patch
import copy,json
from models_v2.gl3v.gibrid import options_head_guard841 as G,options_guard841 as I,options_lineage841 as L,a1_native840 as N

def check():
    keys=N.expected_keys();base=dict(scope=I.SCOPE,source_code_lock_sha256='inputcode',input_auth_sha256='inputauth',lineage_manifest_sha256='lineagesha',numerical_freeze_sha256='freeze',source_api_grant_sha256='sourceapi')
    gates=[dict(branch=t,h=h,quarters=3 if t=='full' else 9,total=4 if t=='full' else 12,outer=True,passed=True) for t in ('full','T2019') for h in (1,5,22)]
    auth=dict(scope=G.SCOPE,read_allowed=True,head_fit_allowed=True,past_selected_Y_allowed=True,endpoints=['2016-12-31','2018-12-31'],head_caller_code_lock_sha256='lock',input_independent_review='fake_inputproof',input_independent_review_sha256='proof',independent_actual_review='fake_headreview')
    flags=('current_Y_allowed','quality_allowed','significance_allowed','final_allowed','test2019_allowed','OOS_allowed','closed_retrain_allowed');auth.update({k:False for k in flags})
    lock=dict(scope='OPTIONS841_HEAD_CALLER_ONLY',base_input_code_lock_sha256='inputcode',files={'fake_headcaller.py':'code'})
    proof=dict(scope=I.SCOPE,passed=True,files=54,global_potential_passed=True,gates=gates,current_Y_reads=0,head_fit=0,quality=0,final=0,primary_manifest_sha256='manifest',input_auth_sha256='inputauth',source_code_lock_sha256='inputcode',lineage_identity_sha256='lineagesha',numerical_freeze_sha256='freeze',source_api_grant_sha256='sourceapi')
    proof_flags=('source_clock_verified','source_values_verified','native_private_lineage_verified','same_origin_h_verified','weights_geometry_rank_verified','all_civil_native_projection');proof.update({k:True for k in proof_flags})
    manifest=dict(scope=I.SCOPE,permit=base,passed=True,gates=gates,head_fit=0,current_Y_reads=0,quality=0,final=0,arrays={k:dict(file=k+'.npz',sha256='blob') for k in keys})
    review=dict(scope=G.SCOPE,read_allowed=True,head_auth_sha256='auth',head_caller_code_lock_sha256='lock',input_manifest_sha256='manifest',input_independent_review_sha256='proof')
    original=dict(auth=auth,lock=lock,proof=proof,manifest=manifest,review=review,lineage={})
    paths={G.AUTH:'auth',G.DOC/'HEAD_CALLER_CODE_LOCK.json':'lock',G.REPO/'fake_inputproof':'proof',G.INPUT/'manifest.json':'manifest',G.REPO/'fake_headreview':'review',L.IDENTITY:'lineage'}
    frozen_paths=set()
    def scenario(kind=None,field=None,value=None,reorder=False,bad_digest=None,bad_frozen=None,bad_blob=False,extra=False,caller=None):
        docs=copy.deepcopy(original)
        if kind:docs[kind][field]=value
        if reorder:docs['proof']['gates']=list(reversed(docs['proof']['gates']));docs['manifest']['gates']=docs['manifest']['gates'][2:]+docs['manifest']['gates'][:2]
        def read(p,*a,**k):
            if p not in paths:raise AssertionError('unexpected packet/label read:'+str(p))
            return json.dumps(docs[paths[p]])
        def digest(p):return 'changed' if p==bad_digest else paths[p] if p in paths else 'code'
        def frozen(p):
            frozen_paths.add(p)
            if p==bad_frozen:raise ValueError('synthetic uncommitted metadata')
        def glob(p,pattern):
            assert p==G.INPUT and pattern=='*.npz';return [G.INPUT/(k+'.npz') for k in keys]+([G.INPUT/'extra.npz'] if extra else [])
        with patch.object(Path,'read_text',read),patch.object(Path,'glob',glob),patch.object(G,'frozen',frozen),patch.object(G,'digest',digest),patch.object(I,'preflight',return_value=base),patch.object(L,'opaque',return_value='wrong' if bad_blob else 'blob'):
            return G.preflight(caller)
    permit,records,_=scenario(caller=G.REPO/'fake_headcaller.py');assert len(records)==54 and permit==scenario(reorder=True)[0]
    cases=[('auth','scope','FINAL'),('auth','read_allowed',False),('auth','head_fit_allowed',False),('auth','past_selected_Y_allowed',False),('auth','endpoints',['2019-12-31']),('lock','base_input_code_lock_sha256','changed'),('proof','files',53),('proof','global_potential_passed',False),('proof','input_auth_sha256','changed'),('proof','numerical_freeze_sha256','changed'),('proof','source_api_grant_sha256','changed'),('proof','source_code_lock_sha256','changed'),('proof','lineage_identity_sha256','changed'),('manifest','permit',{}),('manifest','arrays',{}),('manifest','current_Y_reads',1),('review','head_auth_sha256','changed'),('review','input_manifest_sha256','changed')]+[('auth',f,True) for f in flags]+[('proof',f,False) for f in proof_flags]+[('proof',f,1) for f in ('current_Y_reads','head_fit','quality','final')]
    bad=copy.deepcopy(gates);bad[0]['quarters']=2;cases.append(('proof','gates',bad))
    bad=copy.deepcopy(gates);bad[0]['h']=2;cases.append(('proof','gates',bad))
    bad=copy.deepcopy(gates);bad[0]['outer']=False;cases.append(('manifest','gates',bad))
    for field,value in [('quarters',-1),('quarters',5),('quarters',3.0),('quarters',True),('h',True),('total',4.0)]:
        bad=copy.deepcopy(gates);bad[0][field]=value;cases.append(('proof','gates',bad))
    count=0
    for kind,field,value in cases:
        try:scenario(kind,field,value)
        except ValueError:count+=1
        else:raise AssertionError('unsafe HEAD metadata accepted:'+kind+':'+field)
    for p in list(frozen_paths):
        try:scenario(bad_frozen=p,caller=G.REPO/'fake_headcaller.py')
        except ValueError:count+=1
        else:raise AssertionError('uncommitted HEAD binding accepted:'+str(p))
    for kwargs in [dict(bad_blob=True),dict(extra=True),dict(caller=G.REPO/'unknown.py'),dict(bad_digest=G.REPO/'fake_headcaller.py'),dict(bad_digest=G.AUTH)]:
        try:scenario(**kwargs)
        except ValueError:count+=1
        else:raise AssertionError('changed HEAD packet/code accepted')
    return dict(passed=True,negative_mutations=count,gate_order_invariant=True,exact54=True,horizons=[1,5,22],past_selected_Y_only=True,actual_arrays=0,actual_labels=0)
if __name__=='__main__':print(check())
