"""Bounded source pilot, no network on import; no retries or mixed-series request."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import hashlib
import csv
import io
import json
import urllib.error
import urllib.parse
import urllib.request
import sys

ROOT=Path(__file__).resolve().parent
DATES=('2014-04-18','2018-01-03','2018-01-04','2018-01-05')
SERIES=('VIXCLS','VXVCLS')
LIMIT=8000

def fetch(series,vintage):
    day=date.fromisoformat(vintage)
    params=dict(id=series,vintage_date=vintage,cosd=str(day-timedelta(days=21)),coed=vintage)
    url='https://alfred.stlouisfed.org/graph/alfredgraph.csv?'+urllib.parse.urlencode(params)
    started=datetime.now(timezone.utc).isoformat()
    if (ROOT/'bodies'/f'{series}_{vintage}.csv').exists():
        raise RuntimeError('Existing attempt must not be repeated')
    status=None;headers={};final=url;error=None
    try:
        with urllib.request.urlopen(url,timeout=30) as f:
            status,headers,final=f.status,dict(f.headers),f.url
            body=f.read(LIMIT+1)
    except urllib.error.HTTPError as e:
        status,headers,final=e.code,dict(e.headers),e.url
        body=e.read(LIMIT+1);error=type(e).__name__
    except Exception as e:
        body=b'';error=type(e).__name__
    received=datetime.now(timezone.utc).isoformat()
    name=f'{series}_{vintage}'
    (ROOT/'bodies').mkdir(exist_ok=True)
    (ROOT/'local_headers').mkdir(exist_ok=True)
    (ROOT/'bodies'/f'{name}.csv').write_bytes(body)
    raw=ROOT/'local_headers'/f'{name}.json'
    raw.write_text(json.dumps(headers,indent=2)+'\n')
    public_headers={k:v for k,v in headers.items() if k.lower() not in ('set-cookie','set-cookie2')}
    actual=next(csv.reader(io.StringIO(body.decode('utf-8-sig',errors='replace'))),[])
    expected=['observation_date',series+'_'+vintage.replace('-','')]
    record=dict(series=series,vintage=vintage,requested_url=url,final_url=final,
        observation_start=params['cosd'],observation_end=params['coed'],status=status,
        error=error,bytes=len(body),body=f'bodies/{name}.csv',
        sha256=hashlib.sha256(body).hexdigest(),request_started_utc=started,receipt_utc=received,
        actual_header=actual,exact_header_pass=actual==expected,
        headers=public_headers,raw_headers_local_only=str(raw),
        raw_headers_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
        earliest_origin=str(day+timedelta(days=2)),body_limit_pass=len(body)<=LIMIT)
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'results'/f'{name}.json').write_text(json.dumps(record,indent=2)+'\n')
    return record

def main():
    if '--fetch' not in sys.argv:
        print('No network: explicit --fetch required');return
    manifest=ROOT/'manifest_remaining8.json'
    if manifest.exists():raise RuntimeError('Existing attempt preserved; no automatic repeat')
    records=[]
    for d in DATES:
        with ThreadPoolExecutor(max_workers=2) as pool:
            pair=list(pool.map(lambda s:fetch(s,d),SERIES))
        records.extend(pair)
        state=dict(plan_requests=8,prior_requests=4,total_request_cap=12,records=records,accepted_http_bytes=sum(x['bytes'] for x in records),
            source_model_admission=False,predictor_admission=False,
            complete=len(records)==8,stopped=False)
        if any(x['status']!=200 or not x['body_limit_pass'] or not x['exact_header_pass'] for x in pair):state['stopped']=True
        manifest.write_text(json.dumps(state,indent=2)+'\n')
        for x in pair:print(x['series'],x['vintage'],x['status'],x['bytes'],flush=True)
        assert state['accepted_http_bytes']+915<=100000
        if state['stopped']:raise RuntimeError('STOP: request failure requires diagnosis; no retry')
    print('Remaining8 source-only responses preserved; no model admission')

if __name__=='__main__':
    main()
