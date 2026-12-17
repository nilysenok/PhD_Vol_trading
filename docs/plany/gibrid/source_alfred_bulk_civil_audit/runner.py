"""Offline bank audit runner; actual cells require explicit separately frozen grant."""
from pathlib import Path
from datetime import date,timedelta
from decimal import Decimal,InvalidOperation
from hashlib import sha256
import csv,json,argparse
from . import admission as A
from .diagnostics import summarize
from .snapshot import REPO,BASE,sha,safe
from .reader import raw_maps,parse_maps,state,pairs,compare_maps
from ..source_alfred_bulk_parity.metadata import Schema,need,ParityStop
from ..source_alfred_bulk_parity.parity import solo_raw
from ..source_alfred_bulk_civil.archive import BulkArchive

def run(grant_path):
    grant,paths=A.authorize(grant_path)
    output=A.HERE/'ACTUAL_SOURCE_AUDIT.json';need(not output.exists(),'immutable audit outcome exists')
    bank,v2=[json.loads(p.read_text()) for p in paths]
    need(bank['kind']=='FULL_CIVIL_METADATA_CHECKPOINT' and v2['kind']=='EXACT_V2_CHECKPOINT_ACCEPTED_SUBSET','snapshot type')
    from .provenance import recovery
    need(recovery(REPO/bank['root'])==bank['recovery_provenance'],'frozen recovery lineage drift')
    for name in ('independent_metadata_review','independent_metadata_report'):
        need(sha(REPO/bank[name])==bank[name+'_sha256'],'independent metadata phase drift')
    metadata_phase=json.loads((REPO/bank['independent_metadata_review']).read_text())
    need(metadata_phase.get('passed') is True and metadata_phase.get('transport_metadata_only') is True and metadata_phase.get('source_numeric_cells_parsed')==0,'independent metadata phase scope')
    need(metadata_phase['keys']==3334 and len(metadata_phase['carriers'])==28,'independent metadata phase count')
    signed={x['batch_id']:x for x in metadata_phase['carriers']}
    for r in bank['carriers']:
        need(signed[r['batch_id']]['ZIP_sha256']==r['body_sha256'] and signed[r['batch_id']]['metadata_sha256']==r['record_sha256'],'independent metadata exact carrier/result binding')
    plan=BASE/'source_alfred_bulk_civil_plan'
    for name,field in [('manifest.json','plan_sha256'),('BATCHES.csv','batches_sha256'),('KEYS.csv','keys_sha256')]:need(sha(plan/name)==bank[field],'bank plan binding')
    with (plan/'BATCHES.csv').open() as inp:rows=list(csv.DictReader(inp))
    expected={(r['series'],v) for r in rows for v in r['vintages'].split()}
    need(len(expected)==3334 and len(rows)==28,'exact3334/28 plan')
    need({x['batch_id'] for x in bank['carriers']}=={r['batch_id'] for r in rows} and len(bank['carriers'])==28,'exact28 carriers')
    need({x['key'] for x in bank['derived']}=={s+'_'+v for s,v in expected} and len(bank['derived'])==3334,'exact3334 derived')
    for label in ('run_result','budget'):
        need(sha(REPO/bank[label])==bank[label+'_sha256'],'completion checkpoint drift')
    completion=json.loads((REPO/bank['run_result']).read_text())
    need(completion['transport_metadata_complete'] is True and completion['carriers']==28 and completion['derived_keys']==3334,'incomplete bank STOP')
    need(sha(REPO/v2['checkpoint'])==v2['checkpoint_sha256'],'V2 frozen checkpoint drift')
    old_plan=BASE/'source_alfred_vix_method/DENSE_REQUESTS.csv'
    need(sha(old_plan)==v2['original_plan_sha256'],'V2 original plan drift')
    with old_plan.open() as inp:old_rows=list(csv.DictReader(inp))
    prefix=set(sorted({r['origin'] for r in old_rows})[:v2['dates']])
    expected_v2={r['series']+'_'+r['vintage'] for r in old_rows if r['origin'] in prefix or r['reuse_sha256']}
    need({r['key'] for r in v2['records']}==expected_v2 and len(v2['records'])==len(expected_v2),'exact checkpoint prefix plus2reuse')
    # Verify ALL metadata/body hashes before parsing ANY observation CSV rows.
    blobs={};solo_bodies={}
    for r in bank['carriers']+v2['records']:
        need(sha(REPO/r['record'])==r['record_sha256'],'frozen record drift')
        info=json.loads((REPO/r['record']).read_text())
        need(info.get('status_kind') in ('ACCEPTED','CARRIER_METADATA_ACCEPTED'),'nonaccepted frozen record')
        need(sha(REPO/r['body'])==r['body_sha256'],'frozen body drift')
    for r in bank['carriers']:blobs[r['batch_id']]=(REPO/r['body']).read_bytes()
    for r in v2['records']:solo_bodies[r['key']]=(REPO/r['body']).read_bytes()
    for r in bank['carriers']:need(sha256(blobs[r['batch_id']]).hexdigest()==r['body_sha256'],'loaded bank byte SHA')
    for r in v2['records']:need(sha256(solo_bodies[r['key']]).hexdigest()==r['body_sha256'],'loaded V2 byte SHA')
    for d in bank['derived']:need(sha(REPO/d['path'])==d['sha256'],'derived key drift')
    raw_finite={}
    for row in rows:
        m=raw_maps(blobs[row['batch_id']],row);need(not(set(m)&set(raw_finite)),'duplicate bank key');raw_finite.update(m)
    need(set(raw_finite)==expected,'full bank finite key set')
    raw_solo={}
    for r in v2['records']:
        key=(r['series'],r['vintage']);need(key not in raw_solo,'duplicate frozen V2 key')
        schema=Schema(r['series'],(r['vintage'],),r['start'],r['end'],'README.txt','unused.csv')
        binding=dict(series=r['series'],vintage=r['vintage'],observation_start=r['start'],observation_end=r['end'],body_sha256=r['body_sha256'])
        raw=solo_raw(binding,solo_bodies[r['key']],schema);values={}
        for d,(token,) in raw.items():
            if token not in ('.',''):
                values[str(d)]=token
        raw_solo[key]=values
    finite=parse_maps(raw_finite);solo=parse_maps(raw_solo)
    compared=compare_maps(finite,solo)
    states={key:state(*key,values) for key,values in finite.items()}
    archive=BulkArchive(REPO/bank['root'],rows=rows,numeric_source_authorized=True)
    for (series,vintage),s in states.items():need(archive.state(s['origin'],series)==s,'production source API differs')
    paired=pairs(states)
    result=dict(passed=True,keys=len(finite),V2_full_map_compared=compared,states_verified=len(states),
        paired_same_observation=sum(p['aligned'] for p in paired),paired_not_aligned=sum(not p['aligned'] for p in paired),
        paired_date_trace=paired,source_diagnostics=summarize(states),bank_snapshot_sha256=grant['bank_snapshot_sha256'],v2_snapshot_sha256=grant['v2_snapshot_sha256'],
        source_model_admission=False,predictor_admission=False,network_requests=0,russian_target_reads=0,forecast_value_reads=0)
    output.write_text(json.dumps(result,indent=2)+'\n');return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--offline-grant',type=Path)
    print(json.dumps(run(p.parse_args().offline_grant),indent=2))

if __name__=='__main__':main()
