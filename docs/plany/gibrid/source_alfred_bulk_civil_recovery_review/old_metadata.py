"""Independent immutable first-attempt receipt audit, no source numeric parsing."""
from pathlib import Path
from hashlib import sha256
import json
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'source_alfred_bulk_civil/work'


def verify():
    report=json.loads((OLD/'RUN_RESULT.json').read_text());budget=json.loads((OLD/'budget.json').read_text())
    assert report['transport_metadata_complete'] is False
    assert report['carriers']==7 and report['derived_keys']==896 and report['http_attempts']==10
    assert report['observed_body_bytes']==648308 and budget['done_bytes']==648308
    assert budget['stop'] is True and not budget['holds'] and budget['requests']==10
    receipts=list((OLD/'http_results').glob('*.json'));assert len(receipts)==10
    sums=0;failed=[]
    for p in receipts:
        r=json.loads(p.read_text());name=r['request_id'];series='VXVCLS' if name.startswith(('VXVCLS','FORM_VXVCLS')) else 'VIXCLS'
        raw=OLD/'local_raw'/series/(name+'.body');body=raw.read_bytes()
        assert len(body)==r['bytes'] and sha256(body).hexdigest()==r['body_sha256'];sums+=len(body)
        assert (OLD/'http_intents'/(name+'.json')).exists()
        if r['error_type'] is not None:failed.append((name,r))
    assert sums==648308 and len(failed)==1
    name,r=failed[0];assert name=='VIXCLS_C04_POST' and r['error_type']=='URLError'
    assert r['status'] is None and r['bytes']==0
    accepted={p.stem for p in (OLD/'results').glob('*_C*.json')}
    expected={f'VIXCLS_C{k:02d}' for k in range(1,4)}|{f'VXVCLS_C{k:02d}' for k in range(1,5)}
    assert accepted==expected and len(list((OLD/'derived').glob('*.json')))==896
    assert not list(OLD.rglob('*.tmp'))
    files={str(p.relative_to(OLD)):sha256(p.read_bytes()).hexdigest() for p in sorted(OLD.rglob('*')) if p.is_file()}
    return dict(passed=True,old_incomplete_preserved=True,accepted_carriers=sorted(accepted),
        derived_keys=896,HTTP_attempts=10,observed_bytes=648308,old_failure='VIXCLS_C04_POST',
        original_cause='UNKNOWN',source_numeric_reads=0,network_calls=0,
        old_file_sha256=files)


if __name__=='__main__':
    import sys
    result=verify();p=HERE/'old_metadata.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:
        assert not p.exists(),'preserve first old-ledger audit'
        p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: original civil STOP metadata retained; numeric/HTTP0')
