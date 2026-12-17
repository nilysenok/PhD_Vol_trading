"""Artificial metadata/transport/flow fixtures; dataset HTTP and price parsing zero."""
from pathlib import Path
from io import BytesIO
from http.client import IncompleteRead
from unittest.mock import patch
import tempfile,json,socket,urllib.request,urllib.error
from . import admission as A,transport as T
from .contract import metadata,url,SERIES,BODY_CAP,Stop
from .runner import collect
HERE=Path(__file__).resolve().parent


def denied(call):
    try:call()
    except (Stop,ValueError,UnicodeError):return
    raise AssertionError('unsafe fixture admitted')


def body():
    data=b'DATE,OPEN,HIGH,LOW,CLOSE\r\n12/31/2013,OLD,OLD,OLD,OLD\r\n'
    for year in range(2014,2019):data+=('01/02/'+str(year)).encode()+b',\xffOPAQUE,NOT_A_NUMBER,NaN,CLOSED\r\n'
    return data+b'01/01/2019,\xffPROTECTED_FUTURE_NUMERICS\nNOT_A_DATE,\xffLATER_OPAQUE\n'


def response(series,data=None):
    data=body() if data is None else data
    return dict(body=data,headers={'Content-Type':'text/csv','Content-Length':str(len(data)),'Set-Cookie':'DUMMY_PRIVATE_COOKIE'},
        requested_url=url(series),final_url=url(series),status=200,error=None)


class Response:
    def __init__(self,data,target,partial=False):
        self.status=200;self.url=target;self.headers={'Content-Type':'text/csv'}
        self.data=BytesIO(data);self.closed=False;self.partial=partial
    def read(self,n):
        assert n==BODY_CAP+1
        if self.partial:raise IncompleteRead(b'PARTIAL',100)
        return self.data.read(n)
    def close(self):self.closed=True
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def main():
    calls=[]
    def no_socket(*a,**k):raise AssertionError('no dataset network in synthetic')
    with patch.object(socket.socket,'connect',no_socket):
        m=metadata('VIX',response('VIX'))
        assert m['DEV_dates']==[str(y)+'-01-02' for y in range(2014,2019)]
        assert m['protected_tail_present'] and m['later_rows_not_parsed']
        assert not m['price_columns_decoded'] and m['source_value_conversions']==0
        for mutate in ('HEADER','DATE','ORDER','WIDTH','YEAR','URL','LENGTH','TYPE','SIZE','ENCODING'):
            r=response('VIX')
            if mutate=='HEADER':r['body']=r['body'].replace(b'DATE,',b'WRONG,',1)
            if mutate=='DATE':r['body']=r['body'].replace(b'01/02/2014',b'32/02/2014')
            if mutate=='ORDER':r['body']=r['body'].replace(b'01/02/2015',b'01/02/2014')
            if mutate=='WIDTH':r['body']=r['body'].replace(b',NOT_A_NUMBER',b'')
            if mutate=='YEAR':r['body']=r['body'].replace(b'01/02/2016',b'01/03/2015')
            if mutate=='URL':r['final_url']='https://evil.invalid/private'
            if mutate=='LENGTH':r['headers']['Content-Length']='1'
            if mutate=='TYPE':r['headers']['Content-Type']='text/html'
            if mutate=='SIZE':r['body']=b'x'*(BODY_CAP+1)
            if mutate=='ENCODING':r['headers']['Content-Encoding']='gzip'
            if mutate not in ('LENGTH','SIZE'):r['headers']['Content-Length']=str(len(r['body']))
            denied(lambda r=r:metadata('VIX',r))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'good'
            def fake(s):calls.append(s);return response(s)
            assert collect(root,dict(synthetic=True),fake) and set(calls)==set(SERIES) and len(calls)==2
            public=''.join(p.read_text() for p in (root/'results').glob('*.json'))
            assert 'DUMMY_PRIVATE_COOKIE' not in public and 'PROTECTED_FUTURE_NUMERICS' not in public
            assert 'NOT_A_NUMBER' not in public and len(list((root/'local_raw').glob('*.body')))==2
            denied(lambda:collect(root,{},fake))
            calls.clear()
            def bad(s):
                calls.append(s);r=response(s)
                if s=='VIX':r['final_url']='https://evil.invalid/DUMMY_PATH?secret=DUMMY_TOKEN'
                return r
            failed=Path(tmp)/'failed';assert not collect(failed,{},bad) and len(calls)==2
            assert len(list((failed/'results').glob('*.json')))==2 and (failed/'STOP.json').exists()
            assert all('DUMMY_TOKEN' not in p.read_text() for p in (failed/'results').glob('*.json'))
        with patch.object(Path,'read_bytes',side_effect=AssertionError('before root grant')):denied(lambda:T.HTTPTransport(None))
        with patch.object(A,'authorize',return_value={}),patch.object(T,'request',return_value={}) as request:
            transport=T.HTTPTransport(None);transport('VIX');transport('VIX3M')
            denied(lambda:transport('VIX'));denied(lambda:transport('OTHER'));assert request.call_count==2
        for partial in (False,True):
            r=Response(b'dummy',url('VIX'),partial)
            class Opener:
                def open(self,target,timeout):assert target==url('VIX') and timeout==30;return r
            with patch.object(urllib.request,'build_opener',return_value=Opener()):out=T.request('VIX')
            assert r.closed
            if partial:assert out['error']=='IncompleteRead' and out['body']==b'PARTIAL' and out['observed_body_bytes']==7
        report=dict(passed=True,synthetic_only=True,dataset_HTTP_requests=0,source_value_conversions=0,
            price_columns_decoded=False,later_numerical_fields_opaque=True,code_digest=A.code_digest(),
            source_model_admission=False,predictor_admission=False)
    (HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: CBOE two-artifact metadata fixtures; dataset HTTP/price parsing0')


if __name__=='__main__':main()
