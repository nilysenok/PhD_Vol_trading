"""Independent opaque-lineage mutation suite, using invented metadata only."""
from pathlib import Path
from unittest.mock import patch
import copy,json
from models_v2.gl3v.gibrid import options_lineage841 as L

def check():
    expected=L.expected_keys();docs={name:dict(passed=True,files=54) for name in L.METADATA}
    digest=lambda p:'d:'+str(p)
    native=dict(scope='CIVIL_OWN_LJ_DEV_PARITY_ONLY',keys=54,records=[dict(key=k,file=k+'.npz',sha256='blob') for k in sorted(expected)],branches=[dict(branch=t,endpoint=e,append_log_sha256='blob',issue_ledger_sha256='key_'+t,request_count=1) for t,e in [('full','2016-12-31'),('T2019','2018-12-31')]],final_panels_read=0,metrics_computed=0,oracle_as_input=False)
    proof=dict(passed=True,files=54,bitwise_matrices=216,raw_DEV_physical_calendar=True,immutable_teacher_denominators_checked=True,scope='CIVIL_DEV_ENGINEERING_PARITY_ONLY',metrics_computed=0,oracle_as_input=False,source_model_admission=False,final_admission=False,artifacts=[dict(key=k,sha256='blob') for k in sorted(expected)])
    support=dict(passed=True,primary_manifest_sha256=digest(L.ROOT/'civil_provider_dev/data/manifest.json'),scope='DEV_LEDGER_SUPPORT_ONLY',extra_civil_scoring=False,final_reads=0,metrics_computed=0,ledger_sha256={'full':'key_full','T2019':'key_T2019'})
    keys=dict(passed=True,keys_metadata_admitted=True,source_completeness_admitted=True,source_quality_drop=False,scope='S01_CANONICAL_KEYS_AS_STORED_DEV_ONLY',columns=['date','ticker'],endpoints=['2016-12-31','2018-12-31'],completeness='AS_STORED_ONLY',declared_coverage_start='2014-01-01',fixed17=list(L.NAMES),true_market_completeness=False,actual_delivery_claim=False,numeric_read_authorized=False,source_path='invented_raw',source_file_sha256='blob',source_identity_receipt_sha256=digest(L.ROOT/'source_s01_canonical_keys/BYTE_IDENTITY.json'),prefixes=['invented'])
    keys.update(source_metadata='fake_sources.csv',source_metadata_sha256=digest(L.REPO/'fake_sources.csv'))
    identity=dict(source_path=keys['source_path'],source_file_sha256='blob',sealed_code_chain_sha256={'fake_resolver.py':digest(L.REPO/'fake_resolver.py')})
    names=dict(native='civil_provider_dev/data/manifest.json',proof='civil_provider_dev_review/actual_validation.json',support='civil_provider_dev_actual_support/support_validation.json',keys='source_s01_canonical_keys/KEYS_VERDICT.json',identity='source_s01_canonical_keys/BYTE_IDENTITY.json')
    for key,value in [('native',native),('proof',proof),('support',support),('keys',keys),('identity',identity)]:docs[names[key]]=value
    docs['revision_831/anchor_audit.json']['current_y_read']=False
    docs['early_837/manifest.json']={'native_source':{k:'blob' for k in expected}}
    docs['source_s01_canonical_keys_review/actual_validation.json']=dict(passed=True,keys_projection_verified=True,source_verdict_sha256=digest(L.ROOT/names['keys']))
    def scenario(kind=None,field=None,value=None,corrupt=None,bad_frozen=None):
        data=copy.deepcopy(docs)
        if kind:data[names[kind]][field]=value
        def read(p,*args,**kwargs):
            relative=str(p.relative_to(L.ROOT))
            if relative not in data:raise AssertionError('attempt to decode opaque payload:'+relative)
            return json.dumps(data[relative])
        def opaque(p):return 'wrong' if str(p)==corrupt else 'blob'
        def frozen(p):
            if p==bad_frozen:raise ValueError('synthetic uncommitted source CSV')
        with patch.object(Path,'read_text',read),patch.object(L,'frozen',frozen),patch.object(L,'digest',digest),patch.object(L,'opaque',opaque):return L.snapshot()
    result=scenario();assert len(result['records'])==54 and len(result['ledgers'])==2
    assert all(r['legacy_private_active']['allowed_fields']==['active'] for r in result['records'].values())
    changed=copy.deepcopy(proof['artifacts']);changed[0]['sha256']='wrong'
    bad_alias=copy.deepcopy(native['branches']);bad_alias[1]['endpoint']='2019-12-31'
    bad_file=copy.deepcopy(native['records']);bad_file[0]['file']='wrong_horizon.npz'
    cases=[('keys','source_metadata_sha256','wrong'),('keys','source_metadata','other.csv'),('native','branches',bad_alias),('native','records',bad_file),('proof','artifacts',changed),('proof','artifacts',proof['artifacts'][:-1]),('native','branches',native['branches']+[native['branches'][0]]),('native','branches',[native['branches'][0]]*2),('native','scope','FINAL'),('proof','scope','FINAL'),('support','scope','FINAL'),('support','extra_civil_scoring',True),('support','final_reads',1),('keys','fixed17',list(L.NAMES)[::-1]),('keys','columns',['date','ticker','RV']),('keys','source_quality_drop',True),('keys','endpoints',['2019-12-31']),('identity','source_path','different')]
    count=0
    for kind,field,value in cases:
        try:scenario(kind,field,value)
        except ValueError:count+=1
        else:raise AssertionError('unsafe lineage accepted:'+kind+':'+field)
    for path in [keys['source_path'],str(L.ROOT/'civil_provider_dev/data/full_civil_issues.jsonl'),str(L.ROOT/'early_835'/sorted(expected)[0])+'.npz']:
        try:scenario(corrupt=path)
        except ValueError:count+=1
        else:raise AssertionError('opaque byte mutation accepted:'+path)
    try:scenario(bad_frozen=L.REPO/'fake_sources.csv')
    except ValueError:count+=1
    else:raise AssertionError('uncommitted source CSV accepted')
    return dict(passed=True,negative_mutations=count,invented_records=54,opaque_classes=3,legacy_Q_allowed_fields=['active'],actual_arrays=0,JSONL_rows_decoded=0,source_values=0)
if __name__=='__main__':print(check())
