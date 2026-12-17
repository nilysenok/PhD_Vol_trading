"""Independent frozen old ledger identity audit; never parse quote values."""
from pathlib import Path
import hashlib,json,sys
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'source_alfred_vix_dense/work'
PLAN=HERE.parent/'source_alfred_vix_method/DENSE_REQUESTS.csv'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def audit():
    import csv
    with PLAN.open() as f:rows=list(csv.DictReader(f))
    expected={r['series']+'_'+r['vintage']:r for r in rows}
    records={};bindings={}
    for p in sorted((OLD/'results').glob('*.json')):
        r=json.loads(p.read_text());key=r['key'];assert key==p.stem and key in expected and key not in records
        row=expected[key]
        for k in ('origin','series','vintage'):assert r[k]==row[k]
        body=OLD/r['body'];intent=OLD/'intents'/p.name
        assert body.name==key+'.csv' and sha(body)==r['body_sha256'] and body.stat().st_size==r['bytes']
        trace=json.loads(intent.read_text());assert trace['key']==key and trace['request']==r['requested_url']
        assert not any(k.lower() in ('set-cookie','set-cookie2') for k in r['headers'])
        assert r['source_model_admission'] is False and r['predictor_admission'] is False
        records[key]=r
        bindings[key]=dict(result_sha256=sha(p),intent_sha256=sha(intent),body_sha256=sha(body),bytes=r['bytes'])
    resultkeys=set(records)
    assert {p.stem for p in (OLD/'intents').glob('*.json')}==resultkeys
    assert {p.stem for p in (OLD/'bodies').glob('*.csv')}==resultkeys
    assert not list(OLD.rglob('*.tmp'))
    good=sorted(k for k,r in records.items() if r['status_kind']=='ACCEPTED')
    bad=sorted(k for k,r in records.items() if r['status_kind']!='ACCEPTED')
    assert len(records)==372 and len(good)==371 and bad==['VXVCLS_2015-03-02']
    failed=records[bad[0]];assert failed['error']=='URLError' and failed['status'] is None
    modes={mode:sum(r['mode']==mode for r in records.values()) for mode in ('NETWORK','REUSE_VERIFIED_EXACT')}
    assert modes=={'NETWORK':370,'REUSE_VERIFIED_EXACT':2}
    remaining=sorted(set(expected)-resultkeys);assert len(remaining)==1932
    return dict(passed=True,old_records=372,accepted=371,rejected=1,orphans=0,mode_counts=modes,
        old_bytes=sum(r['bytes'] for r in records.values()),failed_key=bad[0],
        original_failure_reason='UNKNOWN',exact_unattempted_keys=remaining,
        recovery_requests=1933,controlled_retry=1,forecast_or_target_values_parsed=False,
        record_bindings=bindings,plan_sha256=sha(PLAN))

if __name__=='__main__':
    result=audit();p=HERE/'old_ledger_audit.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS:372immutable attempts;371accepted/1rejected;1932unattempted; no quote parsing')
