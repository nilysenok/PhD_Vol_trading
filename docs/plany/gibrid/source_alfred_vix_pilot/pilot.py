"""Bounded source pilot, no network on import; no retries or mixed-series request."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import hashlib
import json
import urllib.error
import urllib.parse
import urllib.request
import sys

ROOT=Path(__file__).resolve().parent
DATES=('2014-04-16','2014-04-17','2014-04-18','2018-01-03','2018-01-04','2018-01-05')
SERIES=('VIXCLS','VXVCLS')
LIMIT=8000

def fetch(series,vintage):
    day=date.fromisoformat(vintage)
    params=dict(id=series,vintage_date=vintage,cosd=str(day-timedelta(days=21)),coed=vintage)
    url='https://alfred.stlouisfed.org/graph/alfredgraph.csv?'+urllib.parse.urlencode(params)
    received=datetime.now(timezone.utc).isoformat()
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
    name=f'{series}_{vintage}'
    (ROOT/'bodies').mkdir(exist_ok=True)
    (ROOT/'local_headers').mkdir(exist_ok=True)
    (ROOT/'bodies'/f'{name}.csv').write_bytes(body)
    raw=ROOT/'local_headers'/f'{name}.json'
    raw.write_text(json.dumps(headers,indent=2)+'\n')
    public_headers={k:v for k,v in headers.items() if k.lower() not in ('set-cookie','set-cookie2')}
    return dict(series=series,vintage=vintage,requested_url=url,final_url=final,
        observation_start=params['cosd'],observation_end=params['coed'],status=status,
        error=error,bytes=len(body),body=f'bodies/{name}.csv',
        sha256=hashlib.sha256(body).hexdigest(),receipt_utc=received,
        headers=public_headers,raw_headers_local_only=str(raw),
        raw_headers_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
        earliest_origin=str(day+timedelta(days=2)),body_limit_pass=len(body)<=LIMIT)

def main():
    if '--fetch' not in sys.argv:
        print('No network: explicit --fetch required');return
    manifest=ROOT/'manifest.json'
    if manifest.exists():raise RuntimeError('Existing attempt preserved; no automatic repeat')
    records=[]
    for d in DATES:
        with ThreadPoolExecutor(max_workers=2) as pool:
            pair=list(pool.map(lambda s:fetch(s,d),SERIES))
        records.extend(pair)
        state=dict(plan_requests=12,records=records,accepted_http_bytes=sum(x['bytes'] for x in records),
            source_model_admission=False,predictor_admission=False,
            complete=len(records)==12,stopped=False)
        if any(x['status']!=200 or not x['body_limit_pass'] for x in pair):state['stopped']=True
        manifest.write_text(json.dumps(state,indent=2)+'\n')
        for x in pair:print(x['series'],x['vintage'],x['status'],x['bytes'],flush=True)
        assert state['accepted_http_bytes']<=100000
        if state['stopped']:raise RuntimeError('STOP: request failure requires diagnosis; no retry')
    print('12 source-only responses preserved; no admission')

if __name__=='__main__':
    main()
