"""Prepare date-only request plan; does not import network, model, or target data."""
from pathlib import Path
from datetime import date,timedelta
import csv,hashlib,json
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent
ORIGINS=BASE/'source_nfci_pit_review/early520_coverage.json'
PILOT=BASE/'source_alfred_vix_pilot'

def main():
    previous=json.loads(ORIGINS.read_text())
    origins=sorted({r['origin'] for r in previous})
    assert len(origins)==1152 and origins[0]=='2014-06-09' and origins[-1]=='2018-12-29'
    with (ROOT/'DENSE_ORIGINS.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['origin']);w.writerows((x,) for x in origins)
    a=json.loads((PILOT/'manifest_first_pair.json').read_text())['records']
    b=json.loads((PILOT/'manifest_remaining8.json').read_text())['records']
    accepted=[r for r in a if r['series']=='VIXCLS']+b
    approved={(r['series'],r['vintage']):r for r in accepted}
    rows=[]
    for origin in origins:
        d=date.fromisoformat(origin)-timedelta(days=2)
        for series in ('VIXCLS','VXVCLS'):
            r=approved.get((series,str(d)))
            rows.append(dict(origin=origin,series=series,vintage=str(d),
                cosd=str(d-timedelta(days=21)),coed=str(d),
                action='REUSE_VERIFIED_EXACT' if r else 'PROPOSED_NEW_REQUEST',
                reuse_sha256=r['sha256'] if r else '',
                reuse_body=str(PILOT/r['body']) if r else ''))
    assert len(rows)==2304
    with (ROOT/'DENSE_REQUESTS.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    reused=sum(r['action']=='REUSE_VERIFIED_EXACT' for r in rows)
    assert reused==2
    result=dict(plan_only=True,network_requests=0,model_reads=0,russian_target_reads=0,
        origin_source=str(ORIGINS),origin_source_sha256=hashlib.sha256(ORIGINS.read_bytes()).hexdigest(),
        extracted_fields=['origin'],origins=1152,total_series_vintages=2304,reuse_verified=2,
        proposed_new_single_requests=2302,vintage_min=min(r['vintage'] for r in rows),
        vintage_max=max(r['vintage'] for r in rows),
        origins_sha256=hashlib.sha256((ROOT/'DENSE_ORIGINS.csv').read_bytes()).hexdigest(),
        request_plan_sha256=hashlib.sha256((ROOT/'DENSE_REQUESTS.csv').read_bytes()).hexdigest(),
        source_model_admission=False,predictor_admission=False)
    (ROOT/'dense_plan_metadata.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
