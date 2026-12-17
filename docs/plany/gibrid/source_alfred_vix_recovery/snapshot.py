"""Read-only seal and exact recovery schedule; never modifies the old ledger."""
from pathlib import Path
import hashlib,json
from ..source_alfred_vix_dense import contract as C
from ..source_alfred_vix_dense.storage import Ledger
HERE=Path(__file__).resolve().parent
OLD=C.HERE/'work'
FAILED='VXVCLS_2015-03-02'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def snapshot():
    require_absent=[HERE/'OLD_SEAL.json',HERE/'RECOVERY_PLAN.json']
    C.require(not any(p.exists() for p in require_absent),'Snapshot already exists; preserve originals')
    rows=C.load_plan();by={C.key(r):r for r in rows};records={}
    ledger=Ledger(OLD)
    for p in sorted((OLD/'results').glob('*.json')):
        C.require(p.stem in by,'old result outside frozen plan')
        records[p.stem]=ledger.existing(by[p.stem])
    C.require(len(records)==372,'old result count')
    accepted=sorted(k for k,r in records.items() if r['status_kind']=='ACCEPTED')
    rejected=sorted(k for k,r in records.items() if r['status_kind']!='ACCEPTED')
    C.require(len(accepted)==371 and rejected==[FAILED],'old status scope')
    unfinished=[p.name for p in (OLD/'intents').glob('*.json') if not (OLD/'results'/p.name).exists()]
    C.require(not unfinished,'old incomplete intents')
    paths=[p for p in OLD.rglob('*') if p.is_file() and p.name!='.gitignore']
    paths += [C.HERE/'STOP_20150302.json',C.HERE/'STOP_20150302.md']
    files={str(p.relative_to(C.HERE)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(paths)}
    seal=dict(old_code_digest=C.code_digest(),files=files,results=372,accepted=371,rejected=1,
        old_total_accounted_bytes=ledger.total_bytes(),original_cause='UNKNOWN')
    (HERE/'OLD_SEAL.json').write_text(json.dumps(seal,indent=2)+'\n')
    fresh=sorted(set(by)-set(records));C.require(len(fresh)==1932,'unattempted count')
    schedule=[dict(key=k,kind='CONTROLLED_RETRY_ONCE' if k==FAILED else 'NEVER_ATTEMPTED',row=by[k])
              for k in sorted([FAILED]+fresh,key=lambda k:(by[k]['vintage'],by[k]['series']))]
    failed=records[FAILED]
    plan=dict(original_plan_sha256=C.PLAN_SHA,old_seal_sha256=sha(HERE/'OLD_SEAL.json'),
        seed_accepted_keys=accepted,old_rejected_keys=rejected,controlled_retry_key=FAILED,
        original_failure_result_sha256=sha(OLD/'results'/f'{FAILED}.json'),
        original_failure_received_utc=failed['received_utc'],
        inherited_rejected_bytes=sum(r.get('observed_body_bytes',r['bytes']) for r in records.values() if r['status_kind']!='ACCEPTED'),
        old_network_attempts=370,old_reuse=2,new_scheduled=1933,fresh_scheduled=1932,retry_scheduled=1,
        maximum_total_network_attempts=2303,maximum_attempts_including_reuse=2305,
        schedule=schedule,source_model_admission=False,predictor_admission=False)
    (HERE/'RECOVERY_PLAN.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('Snapshot:371 seeds +1 controlled retry +1932 never-attempted; HTTP0')

def verify_files(seal,root):
    root=Path(root);work=root/'work'
    live=[p for p in work.rglob('*') if p.is_file() and p.name!='.gitignore']
    live += [root/'STOP_20150302.json',root/'STOP_20150302.md']
    C.require({str(p.relative_to(root)) for p in live}==set(seal['files']),'old ledger file-set changed')
    for path,r in seal['files'].items():
        p=root/path;C.require(sha(p)==r['sha256'] and p.stat().st_size==r['bytes'],'old immutable ledger changed')

def load_plan(verify_old=True):
    plan=json.loads((HERE/'RECOVERY_PLAN.json').read_text());seal=json.loads((HERE/'OLD_SEAL.json').read_text())
    C.require(sha(HERE/'OLD_SEAL.json')==plan['old_seal_sha256'],'old seal hash')
    C.require(C.code_digest()==seal['old_code_digest'],'signed V1 code changed')
    C.require(plan['original_plan_sha256']==C.PLAN_SHA,'original plan SHA')
    seeds=set(plan['seed_accepted_keys']);scheduled={x['key'] for x in plan['schedule']}
    original={C.key(r) for r in C.load_plan()}
    C.require(len(seeds)==371 and len(scheduled)==1933 and not seeds&scheduled,'seed/schedule partition')
    C.require(seeds|scheduled==original,'required exact unique keys')
    retries=[x['key'] for x in plan['schedule'] if x['kind']=='CONTROLLED_RETRY_ONCE']
    fresh=[x['key'] for x in plan['schedule'] if x['kind']=='NEVER_ATTEMPTED']
    C.require(retries==[FAILED] and len(fresh)==1932 and plan['controlled_retry_key']==FAILED,'exact retry/fresh partition')
    C.require(plan['new_scheduled']==1933 and plan['maximum_total_network_attempts']==2303,'attempt caps')
    C.require(plan['source_model_admission'] is False and plan['predictor_admission'] is False,'recovery model scope')
    if verify_old:verify_files(seal,C.HERE)
    return plan

if __name__=='__main__':snapshot()
