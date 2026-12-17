"""Independent exact V2 recovery schedule and old seal; no quote parsing or HTTP."""
from pathlib import Path
import hashlib,json
from .old_ledger import audit,OLD,HERE as OUT
BASE=OUT.parent;SRC=BASE/'source_alfred_vix_recovery';V1=BASE/'source_alfred_vix_dense'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def verify():
    own=audit();seal=json.loads((SRC/'OLD_SEAL.json').read_text());plan=json.loads((SRC/'RECOVERY_PLAN.json').read_text())
    assert seal['original_cause']=='UNKNOWN' and seal['results']==372 and seal['accepted']==371 and seal['rejected']==1
    assert seal['old_total_accounted_bytes']==own['old_bytes']
    expected={str(p.relative_to(V1)) for p in OLD.rglob('*') if p.is_file() and p.name!='.gitignore'}
    expected|={'STOP_20150302.json','STOP_20150302.md'}
    assert set(seal['files'])==expected
    for name,r in seal['files'].items():
        p=V1/name;assert sha(p)==r['sha256'] and p.stat().st_size==r['bytes']
    assert plan['old_seal_sha256']==sha(SRC/'OLD_SEAL.json') and plan['original_plan_sha256']==own['plan_sha256']
    assert plan['controlled_retry_key']==own['failed_key'] and plan['old_rejected_keys']==[own['failed_key']]
    failed=own['failed_key']
    assert plan['original_failure_result_sha256']==own['record_bindings'][failed]['result_sha256']
    accepted=sorted(set(own['record_bindings'])-{failed})
    assert plan['seed_accepted_keys']==accepted
    schedule=plan['schedule'];expectedkeys=set(own['exact_unattempted_keys'])|{failed}
    assert len(schedule)==1933 and {r['key'] for r in schedule}==expectedkeys
    assert len({r['key'] for r in schedule})==1933
    for r in schedule:
        assert r['kind']==('CONTROLLED_RETRY_ONCE' if r['key']==failed else 'NEVER_ATTEMPTED')
        assert r['key']==r['row']['series']+'_'+r['row']['vintage']
        assert r['row']['action']=='PROPOSED_NEW_REQUEST'
    expectedcounts=dict(inherited_rejected_bytes=0,old_network_attempts=370,old_reuse=2,new_scheduled=1933,
        fresh_scheduled=1932,retry_scheduled=1,maximum_total_network_attempts=2303,maximum_attempts_including_reuse=2305)
    for key,value in expectedcounts.items():assert plan[key]==value
    assert not plan['source_model_admission'] and not plan['predictor_admission']
    connectivity=json.loads((SRC/'CONNECTIVITY.json').read_text())
    assert connectivity['http_requests']==0 and connectivity['old_failure_reason_reconstructed'] is False
    return dict(passed=True,schedule_keys=1933,accepted_seed=371,fresh=1932,retry=1,
        old_bytes=own['old_bytes'],old_file_count=len(expected),no_orphans=True,
        original_cause='UNKNOWN',quotes_parsed=False,http_requests=0,
        old_seal_sha256=sha(SRC/'OLD_SEAL.json'),recovery_plan_sha256=sha(SRC/'RECOVERY_PLAN.json'))

if __name__=='__main__':
    print(json.dumps(verify(),indent=2))
