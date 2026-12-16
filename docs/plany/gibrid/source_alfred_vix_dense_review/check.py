"""Independent pure fixtures and frozen binding checks. Never grants network."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from http.client import IncompleteRead
from urllib.error import HTTPError
import hashlib
import io
import json
import socket
import sys
from docs.plany.gibrid.source_alfred_vix_dense import admission as A
from docs.plany.gibrid.source_alfred_vix_dense import contract as C
from docs.plany.gibrid.source_alfred_vix_dense import synthetic_gates, synthetic_flow, synthetic_admission
from docs.plany.gibrid.source_alfred_vix_dense.transport import HTTPTransport
from docs.plany.gibrid.source_alfred_vix_dense.fixtures import rows

HERE=Path(__file__).resolve().parent

def denied(fn):
    try: fn()
    except C.GateError: return
    raise AssertionError('missing fail-closed rejection')

def bindings():
    denied(lambda: HTTPTransport(None))
    with TemporaryDirectory(dir=HERE) as tmp:
        t=Path(tmp); review=t/'review.json'; grant=t/'grant.json'
        data=dict(passed=True,collector_preparation_passed=True,network_collection_authorized=False,
            source_model_admission=False,predictor_admission=False,code_digest=C.code_digest(),request_plan_sha256=C.PLAN_SHA)
        review.write_text(json.dumps(data))
        root=dict(scope=C.SCOPE,network_admission=True,source_model_admission=False,predictor_admission=False,
            code_digest=C.code_digest(),request_plan_sha256=C.PLAN_SHA,root_commit='1'*40,
            review_sha256=hashlib.sha256(review.read_bytes()).hexdigest())
        grant.write_text(json.dumps(root))
        with patch.object(A,'REVIEW',review):
            sealed=[C.HERE/n for n in C.code_seal()]+[C.METHOD/'DENSE_REQUESTS.csv',C.METHOD/'DENSE_ORIGINS.csv',review]
            def call(bad=None):
                def reader(path,commit):
                    p=A.REPO/path
                    return b'MUTATED' if p==bad else p.read_bytes()
                return A.authorize(grant,reader=reader,head='2'*40,contains=lambda commit,head:True)
            assert call()==root
            for p in sealed: denied(lambda p=p:call(p))
    return len(sealed)

def partial_reads():
    row=rows(1)[0]
    transport=object.__new__(HTTPTransport);transport.rows={C.key(row):row}
    class Response:
        status=200;url=C.url(row);headers={'Content-Type':'application/csv'}
        def __enter__(self): return self
        def __exit__(self,*args): return False
        def read(self,n): raise IncompleteRead(b'PARTIAL',10)
    class Opener:
        def open(self,*args,**kwargs): return Response()
    with patch('urllib.request.build_opener',return_value=Opener()):
        r=transport(row)
    assert r['body']==b'PARTIAL' and r['status']==200 and r['error']
    class BrokenError(HTTPError):
        def read(self,n): raise IncompleteRead(b'ERROR_PARTIAL',10)
    class ErrorOpener:
        def open(self,*args,**kwargs):
            raise BrokenError(C.url(row),502,'gateway',{'Content-Type':'text/html'},io.BytesIO())
    with patch('urllib.request.build_opener',return_value=ErrorOpener()):
        r=transport(row)
    assert r['body']==b'ERROR_PARTIAL' and r['status']==502 and r['error']
    return 2

def verify():
    calls=[]
    work_before=(C.HERE/'work').exists()
    grants_before=set(C.HERE.glob('*admission*.json'))
    def no_socket(*args,**kwargs): calls.append(1); raise AssertionError('network forbidden')
    with patch.object(socket.socket,'connect',no_socket):
        plan=C.load_plan()
        assert len(plan)==2304
        gates=synthetic_gates.run();flow=synthetic_flow.run();auth=synthetic_admission.run()
        paths=bindings();partials=partial_reads()
        assert not calls
    assert (C.HERE/'work').exists()==work_before
    assert set(C.HERE.glob('*admission*.json'))==grants_before
    return dict(passed=True,collector_preparation_passed=True,network_collection_authorized=False,
        source_model_admission=False,predictor_admission=False,code_digest=C.code_digest(),
        request_plan_sha256=C.PLAN_SHA,source_code_sha256=C.code_seal(),
        plan_keys=2304,reuse=2,new_requests=2302,network_calls=0,
        sealed_path_mutations=paths,retained_partial_response_fixtures=partials,
        production_pure=dict(gates=gates,flow=flow,admission=auth))

if __name__=='__main__':
    got=verify();p=HERE/'validation.json'
    if '--check' in sys.argv: assert got==json.loads(p.read_text())
    else: p.write_text(json.dumps(got,indent=2)+'\n')
    print('PASS: independent collector preparation only; network not authorized')
