"""Standalone future QUALITY841 replay metadata gate, before numerical imports."""
from pathlib import Path
from hashlib import sha256
import json,subprocess
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;REPO=HERE.parents[3];DOC=ROOT/'prospective_841';OUT=ROOT/'deep_841/data'
SCOPE='OPTIONS841_DEV_QUALITY_ONLY'
def sha(path):
    value=sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):value.update(chunk)
    return value.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def frozen(path):
    assert subprocess.check_output(['git','show','HEAD:'+str(Path(path).relative_to(REPO))],cwd=REPO)==Path(path).read_bytes()
def keys():
    return {f'{tag}_{b}_{h}' for tag,year in [('full',2016),('T2019',2018)] for b in [f'{y}Q{q}' for y in range(2015,year) for q in (1,2,3,4)]+[str(year)] for h in (1,5,22)}
def gates(values):
    assert len(values)==6 and {(r['branch'],r['h']) for r in values}=={(t,h) for t in ('full','T2019') for h in (1,5,22)}
    for r in values:assert type(r['h']) is int and type(r['quarters']) is int and type(r['total']) is int and r['total']==(4 if r['branch']=='full' else 12) and 0<=r['quarters']<=r['total'] and 4*r['quarters']>=3*r['total'] and r['outer'] is True and r['passed'] is True
    return {(r['branch'],r['h']):(r['quarters'],r['total'],r['outer'],r['passed']) for r in values}
def gate():
    auth_path=DOC/'QUALITY_READ_AUTH.json';a=read(auth_path)
    if not(a['scope']==SCOPE and a['read_allowed'] is True and a['quality_allowed'] is True and a['current_Y_allowed'] is True and a.get('raw_t_diagnostic_allowed') is True):raise ValueError('RESERVE_QUALITY841_NOT_GRANTED')
    assert a['endpoints']==['2016-12-31','2018-12-31'] and a['counter_before']==227246 and a['planned_ledger']==1296 and a['counter_after']==228542
    assert all(a[k] is False for k in ('head_fit_allowed','significance_allowed','final_allowed','test2019_allowed','OOS_allowed','closed_retrain_allowed'))
    checker=HERE/'reserve_ACTUAL_CHECKER_LOCK.json';lock=read(checker);frozen(checker)
    for relative,value in lock['files'].items():p=REPO/relative;frozen(p);assert sha(p)==value
    signature_path=REPO/a['independent_actual_review'];s=read(signature_path)
    head_path=ROOT/'early_841_heads/manifest.json';proof_path=REPO/a['head_independent_review'];identity_path=DOC/'QUALITY_REFERENCE_IDENTITY.json';caller_lock=DOC/'QUALITY_CALLER_CODE_LOCK.json'
    for p in (auth_path,signature_path,head_path,proof_path,identity_path,caller_lock):frozen(p)
    bindings=dict(quality_auth_sha256=sha(auth_path),quality_caller_code_lock_sha256=sha(caller_lock),head_manifest_sha256=sha(head_path),head_independent_review_sha256=sha(proof_path),reference_identity_sha256=sha(identity_path))
    assert s['scope']==SCOPE and s['read_allowed'] is True and all(s[k]==v for k,v in bindings.items())
    assert a['head_independent_review_sha256']==sha(proof_path) and a['reference_identity_sha256']==sha(identity_path) and a['quality_caller_code_lock_sha256']==sha(caller_lock)
    head,proof,identity=map(read,(head_path,proof_path,identity_path));permit=head['permit']
    assert proof['scope']=='OPTIONS841_HEAD_DEV_ONLY' and proof['passed'] is True and proof['global_support_passed'] is True and proof['files']==54 and head['scope']=='OPTIONS841_HEAD_NO_QUALITY' and head['passed'] is True and gates(head['gates'])==gates(proof['gates'])
    assert all(proof[k] is True for k in ('original_Decimal40_certified','exact_native_selected_responses','immutable_input_versions','all_civil_native_projection','A_ONLY_honest'))
    assert all(proof[k]==head[k]==0 for k in ('current_Y_reads','quality','final'))
    expected=dict(primary_manifest_sha256=sha(head_path),head_auth_sha256=permit['head_auth_sha256'],head_caller_code_lock_sha256=permit['head_caller_code_lock_sha256'],input_manifest_sha256=permit['input_manifest_sha256'],input_independent_review_sha256=permit['input_independent_review_sha256'])
    assert all(proof[k]==v for k,v in expected.items()) and identity['scope']=='OPTIONS841_DEV_QUALITY_REFERENCE_BYTES_ONLY'
    heads=head['arrays'];assert set(heads)==set(identity['arrays'])==set(identity['old840_exposure'])==keys()
    base=permit['base_input_permit'];lineage_path=DOC/'NATIVE_LINEAGE_IDENTITY.json';frozen(lineage_path);assert sha(lineage_path)==base['lineage_manifest_sha256'];lineage=read(lineage_path)
    assert lineage['source_path']==base['source_path'] and lineage['source_file_sha256']==base['source_file_sha256'] and set(lineage['records'])==keys()
    for relative,value in lineage['metadata_sha256'].items():p=ROOT/relative;frozen(p);assert sha(p)==value
    key_proof=read(ROOT/'source_s01_canonical_keys/KEYS_VERDICT.json');source_csv=REPO/key_proof['source_metadata'];frozen(source_csv);assert sha(source_csv)==key_proof['source_metadata_sha256']
    assert key_proof['source_path']==lineage['source_path'] and key_proof['source_file_sha256']==lineage['source_file_sha256']
    assert len(lineage['fixed17'])==len(set(lineage['fixed17']))==17
    assert lineage['fixed17']==key_proof['fixed17'] and key_proof['scope']=='S01_CANONICAL_KEYS_AS_STORED_DEV_ONLY' and key_proof['endpoints']==a['endpoints'] and key_proof['declared_coverage_start']=='2014-01-01'
    for key in sorted(keys()):
        assert heads[key]['file']==key+'.npz';assert sha(ROOT/'early_841_heads'/heads[key]['file'])==heads[key]['sha256']
        assert set(identity['arrays'][key])=={'legacy','835','837','838','839','840'}
        for label,row in identity['arrays'][key].items():
            expected_path='early_828/evaluate_'+key+'.npz' if label=='legacy' else ('early_840_A1/' if label=='840' else 'early_'+label+'/')+key+'.npz'
            assert row['path']==expected_path and sha(ROOT/row['path'])==row['sha256']
        row=lineage['records'][key]['civil_native'];assert row['path']=='civil_provider_dev/data/'+key+'.npz' and sha(ROOT/row['path'])==row['sha256']
    assert sha(lineage['source_path'])==lineage['source_file_sha256']
    receipt=read(OUT/'QUALITY_RECEIPT.json');assert receipt['scope']==SCOPE and receipt['ledger_rows']==1296 and receipt['counter_before']==227246 and receipt['counter_after']==228542 and receipt['significance_computed']==receipt['final_panels_read']==0 and receipt['permit']['quality_auth_sha256']==sha(auth_path)
    assert set(receipt['outputs_sha256'])=={'ledger.csv','groups.csv','days.csv','decision.csv'}
    for name,value in receipt['outputs_sha256'].items():assert sha(OUT/name)==value
    assert sha(OUT/'EXPOSURE.jsonl')==receipt['exposure_sha256']
    return dict(auth=a,signature=s,heads=heads,identity=identity,lineage=lineage,receipt=receipt)
