"""Forensic only. No production state construction or model inputs are emitted."""
from pathlib import Path
from hashlib import sha256
import csv,json,argparse
from . import admission as A
from ..source_alfred_bulk_civil_forensic.reader import raw_prefixes
from .compare import compare_all
from ..source_alfred_bulk_civil_audit.snapshot import BASE,REPO,sha
from ..source_alfred_bulk_civil_audit.provenance import recovery
from ..source_alfred_bulk_civil_audit.reader import parse_maps
from ..source_alfred_bulk_parity.metadata import Schema,need
from ..source_alfred_bulk_parity.parity import solo_raw

def run(grant_path):
    g=A.authorize(grant_path);output=A.HERE/'ACTUAL_ALL990_DIAGNOSTIC.json'
    need(not output.exists(),'immutable forensic outcome exists')
    bank=json.loads(A.BANK.read_text());v2=json.loads(A.V2.read_text())
    need(recovery(REPO/bank['root'])==bank['recovery_provenance'],'frozen recovery lineage')
    for key in ('independent_metadata_review','independent_metadata_report','run_result','budget'):
        need(sha(REPO/bank[key])==bank[key+'_sha256'],'metadata phase binding')
    need(sha(REPO/v2['checkpoint'])==v2['checkpoint_sha256'],'local frozen V2marker')
    plan=BASE/'source_alfred_bulk_civil_plan'
    for name,key in [('manifest.json','plan_sha256'),('BATCHES.csv','batches_sha256'),('KEYS.csv','keys_sha256')]:need(sha(plan/name)==bank[key],'plan binding')
    with (plan/'BATCHES.csv').open() as inp:rows=list(csv.DictReader(inp))
    expected={(r['series'],v) for r in rows for v in r['vintages'].split()}
    need(len(expected)==3334 and len(rows)==len(bank['carriers'])==28,'exact3334/28 bank')
    need(len(v2['records'])==990,'exact frozen990 comparison')
    for r in bank['carriers']+v2['records']:need(sha(REPO/r['record'])==r['record_sha256'],'immutable record SHA')
    for r in bank['derived']:need(sha(REPO/r['path'])==r['sha256'],'derived SHA')
    bodies={r['batch_id']:(REPO/r['body']).read_bytes() for r in bank['carriers']}
    solo_bodies={r['key']:(REPO/r['body']).read_bytes() for r in v2['records']}
    for r in bank['carriers']:need(sha256(bodies[r['batch_id']]).hexdigest()==r['body_sha256'],'loadedbankSHA')
    for r in v2['records']:need(sha256(solo_bodies[r['key']]).hexdigest()==r['body_sha256'],'loadedsoloSHA')
    raw={};future=[]
    for row in rows:
        prefix,trace=raw_prefixes(bodies[row['batch_id']],row)
        need(not(set(prefix)&set(raw)),'duplicate column');raw.update(prefix);future.extend(trace)
    need(set(raw)==expected,'exact all3334 maps')
    diag=json.loads(A.DIAG.read_text())
    signature=lambda x:(x['batch_id'],x['vintage'],x['observation_date'],x['raw_token_sha256'])
    original=[cell for batch in diag['batches'] for cell in batch['details']]
    need(sorted(map(signature,future))==sorted(map(signature,original)),'original future anomaly trace changed')
    solo={}
    for r in v2['records']:
        binding=dict(series=r['series'],vintage=r['vintage'],observation_start=r['start'],observation_end=r['end'],body_sha256=r['body_sha256'])
        schema=Schema(r['series'],(r['vintage'],),r['start'],r['end'],'README.txt','unused.csv')
        cells=solo_raw(binding,solo_bodies[r['key']],schema)
        k=(r['series'],r['vintage']);need(k not in solo,'duplicate frozen990 key')
        solo[k]={str(d):token[0] for d,token in cells.items() if token[0] not in ('.','')}
    # Decimal is entered only after all raw geometry, exact future trace and SHA gates.
    finite=parse_maps(raw);reference=parse_maps(solo);comparison=compare_all(finite,reference)
    prefixes=[]
    for (series,vintage),cells in sorted(finite.items()):
        canonical=[[d,list(value.as_tuple())] for d,value in sorted(cells.items())]
        prefixes.append(dict(series=series,vintage=vintage,finite_dates=len(cells),
            finite_prefix_sha256=sha256(json.dumps(canonical).encode()).hexdigest()))
    result=dict(forensic_prefix_equality=comparison['any_mismatch_keys']==0,forensic_only=True,wholebank_passed=False,
        original_future_criterion_passed=False,future_trace=future,keys=len(finite),V2_full_map_compared=comparison['compared_keys'],all990_comparison=comparison,
        prefix_audit=prefixes,bank_snapshot_sha256=g['bank_snapshot_sha256'],v2_snapshot_sha256=g['v2_snapshot_sha256'],
        original_stop_sha256=g['original_stop_sha256'],source_model_admission=False,predictor_admission=False,
        production_states_emitted=0,network_requests=0,russian_target_reads=0,forecast_value_reads=0)
    with output.open('x') as out:json.dump(result,out,indent=2);out.write('\n')
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--offline-grant',type=Path)
    r=run(p.parse_args().offline_grant);print(json.dumps({k:v for k,v in r.items() if k not in ('prefix_audit','future_trace','all990_comparison')},indent=2))

if __name__=='__main__':main()
