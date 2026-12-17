"""Synthetic transport/flow fixtures; no real source requests or numeric parsing."""
from pathlib import Path
from http.client import IncompleteRead
from unittest.mock import patch
import tempfile,json,socket
from . import admission as A
from .contract import rows,url,key,validate
from .runner import collect
from .transport import read,HTTPTransport
from ..source_alfred_bulk_parity.metadata import ParityStop
HERE=Path(__file__).resolve().parent

def response(r,bad=False):
    body=('observation_date,'+r['series']+'_'+r['vintage'].replace('-','')+'\n'+r['vintage']+',10\n').encode()
    if r['phase']=='EXTENDED':body+=b'2018-10-08,11\n'
    if bad:body=body.replace(r['vintage'].replace('-','').encode(),b'20261216')
    return dict(body=body,requested_url=url(r),final_url=url(r),status=200,error=None,
        headers={'Content-Type':'text/csv','Content-Length':str(len(body)),'Set-Cookie':'artificial_private_cookie'})

def main():
    old=socket.socket.connect
    def no_socket(*a,**k):raise AssertionError('no HTTP')
    socket.socket.connect=no_socket
    try:
        calls=[]
        def fake(r):calls.append(key(r));return response(r)
        with tempfile.TemporaryDirectory() as td:
            work=Path(td)/'full';assert collect(work,dict(extended_metadata_diagnostic=True),fake)
            assert len(calls)==12 and len(set(calls))==12
            x=json.loads((work/'results'/(key(rows('EXTENDED')[0])+'.json')).read_text())
            assert x['accepted'] and not x['checked']['original_future_criterion_passed']
            assert 'artificial_private_cookie' not in (work/'results'/(key(rows('NORMAL')[0])+'.json')).read_text()
            try:collect(work,dict(extended_metadata_diagnostic=True),fake)
            except ParityStop:pass
            else:raise AssertionError('existing work auto-reentered')
            calls.clear();work=Path(td)/'normal';assert collect(work,dict(extended_metadata_diagnostic=False),fake);assert len(calls)==6
            calls.clear()
            def wrong(r):calls.append(key(r));return response(r,bad=r['series']=='VIXCLS')
            work=Path(td)/'wrong';assert not collect(work,dict(extended_metadata_diagnostic=True),wrong)
            assert len(calls)==2 and len(list((work/'results').glob('*.json')))==2 and (work/'STOP.json').exists()
        for mutate in ('URL','LENGTH','TYPE','SIZE'):
            r=rows('NORMAL')[0];x=response(r)
            if mutate=='URL':x['final_url']='https://example.org/'
            if mutate=='LENGTH':x['headers']['Content-Length']='1'
            if mutate=='TYPE':x['headers']['Content-Type']='text/html'
            if mutate=='SIZE':x['body']=b'x'*8001
            try:validate(r,x)
            except ParityStop:pass
            else:raise AssertionError('mutation admitted')
        class Broken:
            def read(self,n):raise IncompleteRead(b'artificial_partial',10)
        partial,error,details=read(Broken());assert partial==b'artificial_partial' and error=='IncompleteRead' and details['observed_body_bytes']==18
        with patch.object(Path,'read_bytes',side_effect=AssertionError('before root grant')):
            try:HTTPTransport(None)
            except ParityStop:pass
            else:raise AssertionError('no root grant admitted')
        report=dict(passed=True,synthetic_only=True,network_requests=0,numeric_conversions=0,
            code_digest=A.code_digest(),source_model_admission=False,predictor_admission=False)
    finally:socket.socket.connect=old
    (HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: bounded six-key probe fixtures; HTTP/numeric/model0')

if __name__=='__main__':main()
