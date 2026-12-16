"""Offline exact-vintage/date-window/source revision checks only."""
from pathlib import Path
from datetime import date
from decimal import Decimal
import csv
import hashlib
import io
import json

ROOT=Path(__file__).resolve().parent

def main():
    m=json.loads((ROOT/'manifest_remaining8.json').read_text())
    assert m['complete'] and not m['stopped']
    first=json.loads((ROOT/'manifest_first_pair.json').read_text())
    m['records']=[r for r in first['records'] if r['series']=='VIXCLS']+m['records']
    first_stop=json.loads((ROOT/'FIRST_STOP.json').read_text())
    rejected=ROOT/first_stop['quarantine_mapping']['bodies/VXVCLS_2014-04-16.csv']
    rejected_header=next(csv.reader(io.StringIO(rejected.read_text())))
    assert rejected_header==['observation_date','VXVCLS_20261216']
    original=[r for r in first['records'] if r['series']=='VXVCLS'][0]
    assert hashlib.sha256(rejected.read_bytes()).hexdigest()==original['sha256']
    excluded_bytes=0
    for r in first_stop['records']:
        if r['series']=='VIXCLS' and r['vintage']=='2014-04-16':continue
        body_path=first_stop['quarantine_mapping'].get(r['body'],r['body'])
        blob=(ROOT/body_path).read_bytes()
        assert hashlib.sha256(blob).hexdigest()==r['sha256']
        excluded_bytes+=len(blob)
    stats=[];data={} 
    for r in m['records']:
        body=(ROOT/r['body']).read_bytes()
        assert hashlib.sha256(body).hexdigest()==r['sha256']
        if r['status']!=200:
            stats.append(dict(series=r['series'],vintage=r['vintage'],status=r['status'],parsed=False));continue
        rows=list(csv.reader(io.StringIO(body.decode('utf-8-sig'))))
        assert rows and rows[0]==['observation_date',r['series']+'_'+r['vintage'].replace('-','')],rows[:1]
        points={};missing=[]
        for row in rows[1:]:
            assert len(row)==2
            d=date.fromisoformat(row[0]);assert r['observation_start']<=str(d)<=r['observation_end']
            assert str(d)<=r['vintage'] and d not in points
            if row[1] in ('','.','NA','NaN'):points[d]=None;missing.append(str(d))
            else:
                x=Decimal(row[1]);assert x.is_finite() and x>0
                points[d]=x
        assert list(points)==sorted(points)
        known=[d for d,x in points.items() if x is not None]
        latest=max(known) if known else None
        data[(r['series'],r['vintage'])]=points
        stats.append(dict(series=r['series'],vintage=r['vintage'],status=r['status'],parsed=True,
            rows=len(points),known=len(known),missing=len(missing),missing_dates=missing,
            latest_known=str(latest) if latest else None,
            age_at_vintage=(date.fromisoformat(r['vintage'])-latest).days if latest else None,
            age_at_earliest_origin=(date.fromisoformat(r['earliest_origin'])-latest).days if latest else None))
    revisions=[]
    for series in ('VIXCLS','VXVCLS'):
        for year in (2014,2018):
            vintages=sorted(k[1] for k in data if k[0]==series and k[1].startswith(str(year)))
            for a,b in zip(vintages,vintages[1:]):
                x,y=data[(series,a)],data[(series,b)]
                common=set(x)&set(y)
                revisions.append(dict(series=series,older=a,newer=b,common=len(common),
                    numeric_changes=sum(x[d]!=y[d] for d in common if x[d] is not None and y[d] is not None),
                    missingness_changes=sum((x[d] is None)!=(y[d] is None) for d in common),
                    new_known_rows=sum(d not in x and v is not None for d,v in y.items())))
    result=dict(requests=12,verified_snapshots=len(m['records']),body_bytes=sum(r['bytes'] for r in m['records'])+excluded_bytes,
        complete=m['complete'],stopped=m['stopped'],statistics=stats,revisions=revisions,
        source_model_admission=False,predictor_admission=False)
    assert result['requests']<=12 and result['body_bytes']<=100000
    (ROOT/'validation_verified.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
