"""Independent fake metadata QUALITY binding mutations; no NPZ/source IO."""
from pathlib import Path
from unittest.mock import patch
import copy,json
from models_v2.gl3v.gibrid import a1_quality_guard840 as G,a1_head_guard840 as H,a1_quality_refs840 as F,a1_native840 as N

def check():
    keys=N.expected_keys();permit=dict(source_path='synthetic_source',source_file_sha256='array',source_code_lock_sha256='process',head_caller_code_lock_sha256='head',process_independent_review_sha256='processproof')
    auth=dict(scope='A1_DEV_QUALITY_ONLY',read_allowed=True,quality_allowed=True,current_Y_allowed=True,endpoints=['2016-12-31','2018-12-31'],quality_caller_code_lock_sha256='lock',independent_actual_review='review',head_independent_review='proof',head_independent_review_sha256='proofsha',reference_identity_sha256='identity')
    auth.update({k:False for k in ('significance_allowed','final_allowed','test2019_allowed','OOS_allowed','closed_retrain_allowed')})
    review=dict(scope=auth['scope'],read_allowed=True,quality_auth_sha256='auth',quality_caller_code_lock_sha256='lock',head_independent_review_sha256='proofsha',head_manifest_sha256='manifest',reference_identity_sha256='identity')
    proof=dict(passed=True,global_support_passed=True,files=54,gates=[{'passed':True}]*6,primary_manifest_sha256='manifest',head_auth_sha256='headauth',head_caller_code_lock_sha256='head',process_proof_sha256='processproof',current_Y_reads=0,quality=0,final=0)
    proof.update({k:True for k in ('raw_S01_selected_targets','canonical_h_anchor','decoded_decimal_certified','immutable_process_inputs','civil_native_projection','C_ONLY_honest')})
    manifest=dict(scope='A1_HEAD_NO_QUALITY',permit=permit,passed=True,arrays={k:dict(file=k+'.npz',sha256='array') for k in keys})
    lock=dict(scope='A1_DEV_QUALITY_CALLER_ONLY',base_process_lock_sha256='process',base_head_lock_sha256='head',files={'caller':'code'})
    identity=dict(arrays={k:{} for k in keys})
    base={'auth':auth,'review':review,'proof':proof,'manifest':manifest,'lock':lock,'identity':identity}
    paths={G.AUTH:'auth',G.REPO/'review':'review',G.REPO/'proof':'proof',G.ROOT/'early_840_A1/manifest.json':'manifest',G.DOC/'QUALITY_CALLER_CODE_LOCK.json':'lock',F.IDENTITY:'identity'}
    hashes={'auth':'auth','review':'review','proof':'proofsha','manifest':'manifest','lock':'lock','identity':'identity'}
    def scenario(kind=None,field=None,value=None,bad_digest=None):
        docs=copy.deepcopy(base)
        if kind:docs[kind][field]=value
        def read(path,*args,**kwargs):
            if path not in paths:raise AssertionError('unexpected file read:'+str(path))
            return json.dumps(docs[paths[path]])
        def digest(path):
            if path==bad_digest:return 'changed'
            if path==G.DOC/'HEAD_READ_AUTH.json':return 'headauth'
            return hashes[paths[path]] if path in paths else 'code'
        with patch.object(Path,'read_text',read),patch.object(G,'frozen'),patch.object(G,'digest',digest),patch.object(H,'preflight',return_value=(permit,{},{})),patch.object(H,'opaque',return_value='array'),patch.object(F,'snapshot',return_value=identity):
            return G.preflight('caller')
    scenario();count=0
    for kind,field,value in [('auth','scope','FINAL'),('auth','read_allowed',False),('auth','current_Y_allowed',False),('auth','quality_allowed',False),('auth','endpoints',['2019-12-31']),('review','quality_auth_sha256','changed'),('review','head_manifest_sha256','changed'),('proof','files',53),('proof','gates',[{'passed':False}]*6),('proof','current_Y_reads',1),('proof','decoded_decimal_certified',False),('proof','process_proof_sha256','changed'),('manifest','passed',False),('manifest','permit',{}),('manifest','arrays',{}),('lock','base_head_lock_sha256','changed')]+[('auth',k,True) for k in ('significance_allowed','final_allowed','test2019_allowed','OOS_allowed','closed_retrain_allowed')]:
        try:scenario(kind,field,value)
        except ValueError:count+=1
        else:raise AssertionError('unsafe quality metadata accepted:'+kind+':'+field)
    for path in [G.REPO/'caller',G.AUTH,F.IDENTITY,G.REPO/'proof',G.ROOT/'early_840_A1/manifest.json',G.DOC/'QUALITY_CALLER_CODE_LOCK.json']:
        try:scenario(bad_digest=path)
        except ValueError:count+=1
        else:raise AssertionError('changed binding accepted:'+str(path))
    return dict(passed=True,negative_bindings=count,synthetic_metadata_only=True,currentY_reads=0,reference_artifact_reads=0)
if __name__=='__main__':print(check())
