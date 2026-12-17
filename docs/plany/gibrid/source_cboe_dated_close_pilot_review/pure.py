"""Independent date-only opaque-source and failure-transport fixtures."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from io import BytesIO
from http.client import IncompleteRead
import json,urllib.request
from ..source_cboe_dated_close_pilot import contract as C,transport as T,admission as A
from ..source_cboe_dated_close_pilot.runner import collect

def denied(fn):
    try:fn()
    except (C.Stop,ValueError):return
    raise AssertionError('unsafe source accepted')

def response(series,tail=b'01/01/2019,\xffFUTURE_PRICE\nNOT_DATE,\xffNOT_PARSED\n'):
    raw=C.HEADER+b'\n12/31/2013,\xffPRE,PRE,PRE,PRE\n'
    for y in range(2014,2019):raw+=f'01/02/{y},'.encode()+b'\xffPRICE,NOT_A_FLOAT,NaN,PRIVATE_TOKEN\n'
    raw+=tail
    return dict(body=raw,headers={'Content-Type':'text/csv','Content-Length':str(len(raw)),'Set-Cookie':'DUMMY_PRIVATE'},requested_url=C.url(series),final_url=C.url(series),status=200,error=None)

def check():
    m=C.metadata('VIX',response('VIX'));assert m['DEV_dates']==[f'{y}-01-02' for y in range(2014,2019)]
    alternate=C.metadata('VIX',response('VIX',b'01/01/2019,OTHER\n2014INVALID\xff'*100))
    for field in ('DEV_dates','DEV_rows','pre2014_date_rows','header'):assert m[field]==alternate[field]
    assert m['protected_tail_sha256']!=alternate['protected_tail_sha256'] and not m['price_columns_decoded']
    for field,value in [('final_url','https://evil.invalid/secret'),('requested_url',C.url('VIX3M')),('status',302),('error','IncompleteRead')]:
        r=response('VIX');r[field]=value;denied(lambda:C.metadata('VIX',r))
    for key,value in [('Content-Type','text/html'),('Content-Encoding','gzip'),('Content-Length','1')]:
        r=response('VIX');r['headers'][key]=value;denied(lambda:C.metadata('VIX',r))
    with TemporaryDirectory() as tmp:
        calls=[]
        def fake(series):calls.append(series);return response(series)
        root=Path(tmp)/'run';assert collect(root,{},fake) and len(calls)==2
        public=''.join(p.read_text() for p in (root/'results').glob('*.json'))
        assert all(token not in public for token in ('PRIVATE_TOKEN','DUMMY_PRIVATE','FUTURE_PRICE','NOT_A_FLOAT'))
        denied(lambda:collect(root,{},fake));assert len(calls)==2
        calls.clear()
        def broken(series):calls.append(series);r=response(series);r['error']='IncompleteRead' if series=='VIX' else None;return r
        root=Path(tmp)/'broken';assert not collect(root,{},broken) and len(calls)==2 and len(list((root/'results').glob('*.json')))==2
    class Partial:
        def read(self,n):assert n==C.BODY_CAP+1;raise IncompleteRead(b'PARTIAL',100)
    raw,error,meta=T.read(Partial());assert raw==b'PARTIAL' and error=='IncompleteRead' and meta['observed_body_bytes']==7
    with patch.object(A,'authorize',return_value={}),patch.object(T,'request',side_effect=C.Stop('failed')) as request:
        t=T.HTTPTransport(None);denied(lambda:t('VIX'));denied(lambda:t('VIX'));assert request.call_count==1
    source=Path(C.__file__).read_text();assert 'splitlines' not in source and 'stream.readline()' in source
    assert source.index('if observed>END:')<source.index('opaque=raw[boundary+1:]')
    return dict(passed=True,price_and_tail_opaque=True,changed_future_tail_invariant=True,header_dates_only=True,all_workers_drained=True,no_reentry_or_retry=True,partials_counted=True,HTTP_requests=0,numeric_values_parsed=False)
