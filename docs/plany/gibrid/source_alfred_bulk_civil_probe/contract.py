"""Exact bounded request identities; raw-string gates only."""
from datetime import date,timedelta
from urllib.parse import urlencode
from hashlib import sha256
import csv,io,re
from ..source_alfred_bulk_parity.metadata import need,ParityStop
MISSING=('.', '')
MAX_BODY=8000

def rows(phase):
    need(phase in ('NORMAL','EXTENDED'),'phase')
    return [dict(series=s,vintage=v,start=str(date.fromisoformat(v)-timedelta(days=21)),
        end=v if phase=='NORMAL' else '2018-10-08',phase=phase)
        for v in ('2018-10-05','2018-10-06','2018-10-07') for s in ('VIXCLS','VXVCLS')]

def key(r):return r['phase']+'_'+r['series']+'_'+r['vintage']
def url(r):return 'https://alfred.stlouisfed.org/graph/alfredgraph.csv?'+urlencode(dict(id=r['series'],vintage_date=r['vintage'],cosd=r['start'],coed=r['end']))

def validate(r,response):
    body=response['body'];need(response['requested_url']==url(r) and response['final_url']==url(r),'exact request/final URL')
    need(response['status']==200 and response.get('error') is None,'HTTP/error')
    headers={k.lower():v for k,v in response['headers'].items()}
    need('csv' in headers.get('content-type','').lower(),'CSV content type')
    need(len(body)<=MAX_BODY,'bodycap')
    if 'content-length' in headers:
        need(headers['content-length'].isdigit() and int(headers['content-length'])==len(body),'Content-Length mismatch')
    first,sep,rest=body.partition(b'\n')
    try:header=next(csv.reader([first.decode('utf-8-sig').rstrip('\r')]),[])
    except (UnicodeError,csv.Error) as e:raise ParityStop('header encoding') from e
    need(header==['observation_date',r['series']+'_'+r['vintage'].replace('-','')],'exact header before rows')
    previous=None;raw=[];future=[]
    for row in csv.reader(io.StringIO(rest.decode('utf-8'))):
        need(len(row)==2,'row width');d=date.fromisoformat(row[0]);need(previous is None or d>previous,'date order/duplicates')
        previous=d;need(r['start']<=str(d)<=r['end'],'date outside requested window')
        token=row[1];kind='MISSING_TOKEN' if token in MISSING else ('NUMBER_LIKE_STRING' if re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',token) else 'OTHER_RAW_STRING')
        need(kind!='OTHER_RAW_STRING','invalid raw numeric candidate')
        item=dict(observation_date=str(d),token_kind=kind,token_sha256=sha256(token.encode()).hexdigest())
        raw.append(item)
        if str(d)>r['vintage'] and token not in MISSING:future.append(item)
    return dict(raw_geometry_verified=True,rows=len(raw),raw_trace=raw,
        original_future_criterion_passed=not future,future_nonmissing_trace=future,
        numeric_conversions=0,source_model_admission=False,predictor_admission=False)
