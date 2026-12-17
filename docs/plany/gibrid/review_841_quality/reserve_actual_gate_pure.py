"""Invented-only complete future auditor gate, binding mutations before decoders."""
from pathlib import Path
from unittest.mock import patch
import copy
from . import reserve_actual_gate as G

def check():
    keys=G.keys();names=[str(i) for i in range(17)]
    auth=dict(scope=G.SCOPE,read_allowed=True,quality_allowed=True,current_Y_allowed=True,raw_t_diagnostic_allowed=True,endpoints=['2016-12-31','2018-12-31'],counter_before=227246,planned_ledger=1296,counter_after=228542,independent_actual_review='fake_signature',head_independent_review='fake_proof',quality_caller_code_lock_sha256='caller',head_independent_review_sha256='proof',reference_identity_sha256='identity')
    auth.update({k:False for k in ('head_fit_allowed','significance_allowed','final_allowed','test2019_allowed','OOS_allowed','closed_retrain_allowed')})
    signature=dict(scope=G.SCOPE,read_allowed=True,quality_auth_sha256='auth',quality_caller_code_lock_sha256='caller',head_manifest_sha256='head',head_independent_review_sha256='proof',reference_identity_sha256='identity')
    base=dict(lineage_manifest_sha256='lineage',source_path='invented_raw',source_file_sha256='raw')
    permit=dict(head_auth_sha256='headauth',head_caller_code_lock_sha256='headcode',input_manifest_sha256='inputs',input_independent_review_sha256='inputproof',base_input_permit=base)
    gates=[dict(branch=t,h=h,quarters=3 if t=='full' else 9,total=4 if t=='full' else 12,outer=True,passed=True) for t in ('full','T2019') for h in (1,5,22)]
    head=dict(scope='OPTIONS841_HEAD_NO_QUALITY',passed=True,permit=permit,gates=gates,arrays={k:dict(file=k+'.npz',sha256='blob') for k in keys},current_Y_reads=0,quality=0,final=0)
    proof=dict(scope='OPTIONS841_HEAD_DEV_ONLY',passed=True,global_support_passed=True,files=54,gates=gates,current_Y_reads=0,quality=0,final=0,primary_manifest_sha256='head',head_auth_sha256='headauth',head_caller_code_lock_sha256='headcode',input_manifest_sha256='inputs',input_independent_review_sha256='inputproof')
    proof.update({k:True for k in ('original_Decimal40_certified','exact_native_selected_responses','immutable_input_versions','all_civil_native_projection','A_ONLY_honest')})
    identity=dict(scope='OPTIONS841_DEV_QUALITY_REFERENCE_BYTES_ONLY',arrays={k:{r:dict(path=('early_828/evaluate_' if r=='legacy' else 'early_840_A1/' if r=='840' else 'early_'+r+'/')+k+'.npz',sha256='blob') for r in ('legacy','835','837','838','839','840')} for k in keys},old840_exposure={k:{} for k in keys})
    lineage=dict(source_path='invented_raw',source_file_sha256='raw',fixed17=names,records={k:dict(civil_native=dict(path='civil_provider_dev/data/'+k+'.npz',sha256='blob')) for k in keys},metadata_sha256={'source_s01_canonical_keys/KEYS_VERDICT.json':'keyproof'})
    keyproof=dict(source_path='invented_raw',source_file_sha256='raw',fixed17=names,source_metadata='fake_sources.csv',source_metadata_sha256='csv',scope='S01_CANONICAL_KEYS_AS_STORED_DEV_ONLY',endpoints=auth['endpoints'],declared_coverage_start='2014-01-01')
    receipt=dict(scope=G.SCOPE,ledger_rows=1296,counter_before=227246,counter_after=228542,significance_computed=0,final_panels_read=0,permit=dict(quality_auth_sha256='auth'),outputs_sha256={k:'blob' for k in ('ledger.csv','groups.csv','days.csv','decision.csv')},exposure_sha256='exposure')
    original=dict(auth=auth,signature=signature,head=head,proof=proof,identity=identity,lineage=lineage,keyproof=keyproof,receipt=receipt,checker=dict(files={'fake_checker.py':'code'}),caller={})
    paths={G.DOC/'QUALITY_READ_AUTH.json':'auth',G.REPO/'fake_signature':'signature',G.ROOT/'early_841_heads/manifest.json':'head',G.REPO/'fake_proof':'proof',G.DOC/'QUALITY_REFERENCE_IDENTITY.json':'identity',G.DOC/'NATIVE_LINEAGE_IDENTITY.json':'lineage',G.ROOT/'source_s01_canonical_keys/KEYS_VERDICT.json':'keyproof',G.OUT/'QUALITY_RECEIPT.json':'receipt',G.HERE/'reserve_ACTUAL_CHECKER_LOCK.json':'checker',G.DOC/'QUALITY_CALLER_CODE_LOCK.json':'caller'}
    def scenario(kind=None,field=None,value=None,bad_sha=None,bad_frozen=None):
        data=copy.deepcopy(original)
        if kind:data[kind][field]=value
        def read(p):
            if p not in paths:raise AssertionError('unexpected payload decode:'+str(p))
            return data[paths[p]]
        def sha(p):
            p=Path(p)
            if p==bad_sha:return 'changed'
            if str(p)=='invented_raw':return 'raw'
            if p==G.REPO/'fake_checker.py':return 'code'
            if p==G.REPO/'fake_sources.csv':return 'csv'
            if p==G.OUT/'EXPOSURE.jsonl':return 'exposure'
            return paths.get(p,'blob')
        def frozen(p):
            if p==bad_frozen:raise AssertionError('uncommitted metadata')
        with patch.object(G,'read',read),patch.object(G,'sha',sha),patch.object(G,'frozen',frozen):return G.gate()
    assert len(scenario()['heads'])==54;count=0
    cases=[('auth','read_allowed',False),('auth','raw_t_diagnostic_allowed',False),('auth','endpoints',['2019-12-31']),('auth','head_fit_allowed',True),('auth','planned_ledger',1080),('signature','quality_auth_sha256','changed'),('proof','files',53),('proof','global_support_passed',False),('proof','original_Decimal40_certified',False),('proof','current_Y_reads',1),('head','passed',False),('head','arrays',{}),('identity','arrays',{}),('lineage','source_path','wrong'),('keyproof','source_metadata_sha256','wrong'),('receipt','counter_after',227246)]
    for kind,field,value in cases:
        try:scenario(kind,field,value)
        except (ValueError,AssertionError):count+=1
        else:raise AssertionError('unsafe actual gate accepted:'+kind+':'+field)
    for p in (G.REPO/'fake_checker.py',G.REPO/'fake_sources.csv',G.OUT/'ledger.csv',G.ROOT/'early_841_heads'/(sorted(keys)[0]+'.npz'),Path('invented_raw')):
        try:scenario(bad_sha=p)
        except AssertionError:count+=1
        else:raise AssertionError('artifact hash not enforced:'+str(p))
    try:scenario(bad_frozen=G.DOC/'QUALITY_READ_AUTH.json')
    except AssertionError:count+=1
    else:raise AssertionError('uncommitted auth accepted')
    return dict(passed=True,future_gate_mutations=count,invented_complete_keys=54,actual_decoders=0)
if __name__=='__main__':print(check())
