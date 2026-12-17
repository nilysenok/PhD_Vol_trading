"""Explicit-root once-only independent frozen QUALITY841 audit; no fits/newrules."""
from pathlib import Path
import argparse,csv,json
from . import reserve_actual_gate as G
from . import reserve_reference as R
HERE=Path(__file__).resolve().parent

def rows(name):
    with (G.OUT/name).open(newline='') as stream:return list(csv.DictReader(stream))
def unique(rows_,key):
    result={key(r):r for r in rows_}
    if len(result)!=len(rows_):raise ValueError('duplicate audit table identity')
    return result

def run(check=False):
    metadata=G.gate()
    marker=HERE/'reserve_ACTUAL_AUDIT_INTENT.json'
    intent=(json.dumps(dict(scope=G.SCOPE,quality_auth_sha256=G.sha(G.DOC/'QUALITY_READ_AUTH.json'),receipt_sha256=G.sha(G.OUT/'QUALITY_RECEIPT.json'),checker_lock_sha256=G.sha(HERE/'reserve_ACTUAL_CHECKER_LOCK.json')),sort_keys=True)+'\n').encode()
    if check:assert marker.read_bytes()==intent
    else:
        with marker.open('xb') as stream:stream.write(intent)
    from . import reserve_actual_inputs as I,reserve_actual_tables as T,reserve_actual_t as C
    from .reserve_actual_tables import close
    ledger=unique(rows('ledger.csv'),lambda r:(r['branch'],r['block'],int(r['h']),r['rule']))
    groups=unique(rows('groups.csv'),lambda r:(r['branch'],r['block'],int(r['h']),r['rule'],r['axis'],r['key']))
    daily=unique(rows('days.csv'),lambda r:(r['branch'],r['block'],int(r['h']),r['control'],r['date']))
    decisions=unique(rows('decision.csv'),lambda r:(r['branch'],int(r['h'])))
    exposure=[json.loads(line) for line in (G.OUT/'EXPOSURE.jsonl').read_text().splitlines()]
    if len(exposure)!=54 or [r['key'] for r in exposure]!=sorted(G.keys()):raise ValueError('complete54 exposure order')
    lineage=metadata['lineage'];names=list(lineage['fixed17']);sources={}
    for tag,end in [('full','2016-12-31'),('T2019','2018-12-31')]:sources[tag]=C.load_source(lineage['source_path'],end,names)
    if G.sha(lineage['source_path'])!=lineage['source_file_sha256']:raise ValueError('raw source changed after filtered projection')
    expected_ledger={};expected_groups={};expected_days={};by_block={};by_name={};supports={}
    for number,key in enumerate(sorted(G.keys()),1):
        tag,block,h_text=key.split('_');h=int(h_text);identity=(tag,block,h)
        n,s,y,f=I.load(G.ROOT,key,metadata['identity']['arrays'][key],metadata['heads'][key],lineage['records'][key]['civil_native'],metadata['identity']['old840_exposure'][key])
        assert list(map(str,n))==names
        t=C.matrix(sources[tag],s,n);local,contrib,days,stats,gains=T.compute(n,s,y,f,t)
        expected_ledger.update({(*identity,r):v for r,v in local.items()})
        by_block.setdefault((tag,h),{})[block]=stats;supports.setdefault((tag,h),{})[block]=metadata['heads'][key]['actual_support']
        if 'Q' not in block:
            expected_groups.update({(*identity,*k):v for k,v in contrib.items()});expected_days.update({(*identity,*k):dict(gain=v) for k,v in days.items()});by_name[(tag,h)]=gains
        expected=dict(key=key,ledger_rows=24,counter_after=227246+24*number,labels_sha256=T.value_hash(y),forecasts_sha256={r:T.value_hash(f[r]) for r in R.RULES},rules=list(R.RULES))
        if exposure[number-1]!=expected:raise AssertionError('exact exposure input/counter mismatch:'+key)
        print('CHECK '+key,flush=True)
    T.compare(ledger,expected_ledger,('loss','rmse','mae','n','zeros','days','sha256'));T.compare(groups,expected_groups,('n','dq'));T.compare(daily,expected_days,('gain',))
    assert len(ledger)==1296 and len(decisions)==6
    for pair,row in decisions.items():
        outer='2016' if pair[0]=='full' else '2018';table=by_block[pair];expected=R.decision(list(table),outer,table,by_name[pair],supports[pair]);assert row['rule']=='S841'
        for field,value in expected.items():assert int(row[field])==value,(pair,field,row[field],value)
    admission=sum(int(r['passed']) for r in decisions.values());assert admission==metadata['receipt']['passed']
    return dict(passed=True,scope=G.SCOPE,files=54,ledger=1296,decisions=6,admission=admission,all_group_rows=len(groups),all_daily_rows=len(daily),all_exposure_rows=54,raw_t_membership_independently_verified=True,
        counter_after_verified=228542,counter_updated=False,primary_receipt_sha256=G.sha(G.OUT/'QUALITY_RECEIPT.json'),actual_signature_sha256=G.sha(G.REPO/metadata['auth']['independent_actual_review']),checker_lock_sha256=G.sha(HERE/'reserve_ACTUAL_CHECKER_LOCK.json'),new_rules=0,refits=0,network=0,final=0)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root-authorized',action='store_true');parser.add_argument('--check',action='store_true');args=parser.parse_args()
    if not args.root_authorized:raise ValueError('explicit root QUALITY841 audit command required')
    result=run(args.check);raw=(json.dumps(result,sort_keys=True,indent=2)+'\n').encode();target=HERE/'reserve_ACTUAL_VALIDATION.json'
    if args.check:assert target.read_bytes()==raw
    else:
        with target.open('xb') as stream:stream.write(raw)
    print('PASS independent frozen1296-row QUALITY841 audit')
if __name__=='__main__':main()
