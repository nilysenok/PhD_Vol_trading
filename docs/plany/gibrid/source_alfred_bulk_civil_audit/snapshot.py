"""Metadata-only immutable checkpoints. Bodies are NOT opened here."""
from pathlib import Path
from hashlib import sha256
import csv,json
from ..source_alfred_bulk_parity.metadata import need
BASE=Path(__file__).resolve().parents[1]
REPO=BASE.parents[2]

def sha(path):return sha256(Path(path).read_bytes()).hexdigest()
def once(path,value):
    with Path(path).open('x') as out:json.dump(value,out,sort_keys=True,indent=2);out.write('\n')
def safe(root,name):
    relative=Path(name);need(not relative.is_absolute() and '..' not in relative.parts,'unsafe body path')
    return root/relative

def freeze_v2(root,checkpoint,output):
    root=Path(root);checkpoint=Path(checkpoint);output=Path(output)
    original_checkpoint=checkpoint
    local_marker=output.with_name(output.stem+'_MARKER.json')
    with local_marker.open('xb') as out:out.write(checkpoint.read_bytes())
    checkpoint=local_marker.resolve()
    marker=json.loads(checkpoint.read_text());need(marker.get('status')=='CHUNK_26_DATES_COMPLETE','explicit complete chunk required')
    count=marker['dates'];need(type(count) is int and count>0 and count%26==0,'complete26-date checkpoint')
    plan=BASE/'source_alfred_vix_method/DENSE_REQUESTS.csv'
    with plan.open() as inp:rows=list(csv.DictReader(inp))
    origins=sorted({r['origin'] for r in rows});need(count<=len(origins),'checkpoint beyond plan')
    prefix=set(origins[:count])
    chosen=[r for r in rows if r['origin'] in prefix or r['reuse_sha256']]
    records=[]
    for r in chosen:
        key=r['series']+'_'+r['vintage'];p=root/'results'/(key+'.json');x=json.loads(p.read_text())
        need(x.get('status_kind')=='ACCEPTED','expected frozen accepted key missing')
        need(x['key']==key and x['series']==r['series'] and x['vintage']==r['vintage'],'V2 metadata identity')
        body=safe(root,x['body'])
        records.append(dict(key=key,series=r['series'],vintage=r['vintage'],start=r['cosd'],end=r['coed'],
            record=str(p.relative_to(REPO)),record_sha256=sha(p),body=str(body.relative_to(REPO)),body_sha256=x['body_sha256']))
    once(output,dict(kind='EXACT_V2_CHECKPOINT_ACCEPTED_SUBSET',checkpoint=str(checkpoint.relative_to(REPO)),
        checkpoint_sha256=sha(checkpoint),original_checkpoint=str(original_checkpoint.relative_to(REPO)),
        dates=count,original_plan_sha256=sha(plan),records=records,
        numeric_values_read=False,source_model_admission=False,predictor_admission=False))

def freeze_bank(root,output):
    root=Path(root);plan=BASE/'source_alfred_bulk_civil_plan'
    from .provenance import recovery
    provenance=recovery(root)
    review=BASE/'source_alfred_bulk_civil_review/actual_validation.json'
    report=review.with_name('ACTUAL_REVIEW.md')
    checked=json.loads(review.read_text())
    need(checked.get('passed') is True and checked.get('transport_metadata_only') is True and checked.get('source_numeric_cells_parsed')==0,'independent metadata phase required')
    need(checked['keys']==3334 and len(checked['carriers'])==28,'independent metadata counts')
    need(report.exists(),'independent metadata report required')
    manifest=json.loads((plan/'manifest.json').read_text())
    with (plan/'BATCHES.csv').open() as inp:rows=list(csv.DictReader(inp))
    result=json.loads((root/'RUN_RESULT.json').read_text());budget=json.loads((root/'budget.json').read_text())
    need(result.get('transport_metadata_complete') is True and result['carriers']==28 and result['derived_keys']==3334,'incomplete bank')
    need(not budget['stop'] and not budget['holds'],'bank STOP/inflight')
    expected={r['series']+'_'+v for r in rows for v in r['vintages'].split()}
    need(len(expected)==3334 and {p.stem for p in (root/'derived').glob('*.json')}==expected,'exact3334 derived set')
    carriers=[];derived=[]
    for row in rows:
        p=root/'results'/(row['batch_id']+'.json');x=json.loads(p.read_text())
        need(x['status_kind']=='CARRIER_METADATA_ACCEPTED' and x['batch_id']==row['batch_id'] and x['series']==row['series'],'carrier metadata')
        body=safe(root,x['carrier_file'])
        carriers.append(dict(batch_id=row['batch_id'],record=str(p.relative_to(REPO)),record_sha256=sha(p),
            body=str(body.relative_to(REPO)),body_sha256=x['carrier_sha256']))
    for key in sorted(expected):
        p=root/'derived'/(key+'.json');x=json.loads(p.read_text())
        need(x['series']+'_'+x['vintage']==key,'derived identity')
        derived.append(dict(key=key,path=str(p.relative_to(REPO)),sha256=sha(p)))
    once(output,dict(kind='FULL_CIVIL_METADATA_CHECKPOINT',plan_sha256=sha(plan/'manifest.json'),
        batches_sha256=sha(plan/'BATCHES.csv'),keys_sha256=sha(plan/'KEYS.csv'),
        run_result=str((root/'RUN_RESULT.json').relative_to(REPO)),run_result_sha256=sha(root/'RUN_RESULT.json'),
        budget=str((root/'budget.json').relative_to(REPO)),budget_sha256=sha(root/'budget.json'),
        root=str(root.relative_to(REPO)),carriers=carriers,derived=derived,recovery_provenance=provenance,
        independent_metadata_review=str(review.relative_to(REPO)),independent_metadata_review_sha256=sha(review),
        independent_metadata_report=str(report.relative_to(REPO)),independent_metadata_report_sha256=sha(report),
        numeric_values_read=False,source_model_admission=False,predictor_admission=False))
