"""Mock opener/streams verify V2 trace and close, without real HTTP."""
from http.client import IncompleteRead
from urllib.error import HTTPError,URLError
from unittest.mock import patch
import socket
from ..source_alfred_vix_dense import contract as C
from ..source_alfred_vix_dense.fixtures import rows,response
from ..source_alfred_vix_recovery.transport import HTTPTransport


def run():
    row=rows(1)[0];t=object.__new__(HTTPTransport)
    t.allowed={C.key(row):dict(row=row)};t.plan={'controlled_retry_key':'OTHER'}
    class Stream:
        status=200;url=C.url(row);headers={'Content-Type':'application/csv'}
        def __init__(self,partial=False):self.closed=False;self.partial=partial
        def __enter__(self):return self
        def __exit__(self,*args):self.close()
        def close(self):self.closed=True
        def read(self,n):
            assert n==8001
            if self.partial:raise IncompleteRead(b'PARTIAL',9)
            return response(row)['body']
    normal=Stream();broken=Stream(True)
    class Opener:
        def open(self,*args,**kwargs):return normal
    with patch('urllib.request.build_opener',return_value=Opener()):r=t(row)
    assert normal.closed and r['status']==200 and r['error'] is None
    class ErrorOpener:
        def open(self,*args,**kwargs):raise HTTPError(C.url(row),502,'synthetic',broken.headers,broken)
    with patch('urllib.request.build_opener',return_value=ErrorOpener()):r=t(row)
    assert broken.closed and r['status']==502 and r['body']==b'PARTIAL' and 'IncompleteRead' in r['error']
    class DNSOpener:
        def open(self,*args,**kwargs):raise URLError(socket.gaierror(-2,'synthetic DNS failure'))
    with patch('urllib.request.build_opener',return_value=DNSOpener()):r=t(row)
    assert r['error']=='URLError' and r['reason_type']=='socket.gaierror' and r['reason_errno']==-2
    assert r['status'] is None and r['body']==b'' and 'synthetic DNS failure' in r['reason_detail']
    return dict(passed=True,mocked_transport_cases=3,normal_and_HTTPError_closed=True,
        partial_retained=True,URLError_reason_retained=True,network_requests=0)
