"""Pure V2 fixtures, artificial responses only; no reconstructed market course."""
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError,HTTPError
from http.client import IncompleteRead
import urllib.request,io,socket,json,copy
from ..source_alfred_vix_dense import contract as C
from ..source_alfred_vix_dense.storage import Ledger
from ..source_alfred_vix_dense.driver import worker,run
from ..source_alfred_vix_dense.fixtures import response,FakeTransport
from .snapshot import load_plan,verify_files,sha
from .seed import seed
from .ledger import RecoveryLedger
from .transport import HTTPTransport
from .reason import trace

def denied(fn):
    try:fn()
    except (C.GateError,FileNotFoundError):return
    raise AssertionError('Expected STOP')

def old_addition():
    with TemporaryDirectory() as tmp:
        root=Path(tmp);(root/'work/intents').mkdir(parents=True)
        for p in (root/'STOP_20150302.json',root/'STOP_20150302.md'):p.write_text('fixture')
        seal=dict(files={str(p.relative_to(root)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in root.rglob('*') if p.is_file()})
        verify_files(seal,root)
        p=root/'work/intents/extra.json.tmp';p.write_text('inflight')
        denied(lambda:verify_files(seal,root))
    return True

def seed_budget_resolution():
    rows=C.load_plan()[:4]
    with TemporaryDirectory() as tmp:
        tmp=Path(tmp);old=Ledger(tmp/'old')
        for row in rows[:2]:
            x=response(row)
            if row==rows[1]:x.update(status=502,error='HTTPError',body=b'NONZERO_OLD_REJECT')
            old.begin(row);old.finish(row,x)
        failed=C.key(rows[1]);plan=dict(seed_accepted_keys=[C.key(rows[0])],old_seal_sha256='fixture',
            controlled_retry_key=failed,original_failure_result_sha256=sha(old.path('results',rows[1])),
            inherited_rejected_bytes=len(b'NONZERO_OLD_REJECT'),schedule=[dict(key=C.key(r)) for r in rows[1:]])
        seed(tmp/'new',plan=plan,old=old.root,seal_sha='fixture')
        seal=dict(files={'work/'+str(p.relative_to(old.root)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in old.root.rglob('*') if p.is_file()})
        new=RecoveryLedger(tmp/'new',plan,seal=seal);assert new.total_bytes()==old.total_bytes()
        base=new.total_bytes();record=worker(rows[1],new,FakeTransport())
        assert record['attempt_number']==2 and new.total_bytes()==base+record['bytes']
        assert sha(old.path('results',rows[1]))==plan['original_failure_result_sha256']
        outcome=new.root/'resolution/attempt2_outcome.json';saved=outcome.read_bytes()
        assert new.existing(rows[1])['status_kind']=='ACCEPTED'
        outcome.unlink();denied(lambda:new.existing(rows[1]));outcome.write_bytes(saved)
        broken=json.loads(saved);broken['new_body_sha256']='wrong';outcome.write_text(json.dumps(broken))
        denied(lambda:new.existing(rows[1]));outcome.write_bytes(saved)
        f=FakeTransport(barrier=True);run(rows,new,f);assert len(f.calls)==2
        for row in rows[2:]:
            rec=new.existing(row);assert rec['attempt_number']==1 and rec['previous_failure_result_sha256'] is None
        expected=old.total_bytes()+sum(new.existing(r)['bytes'] for r in rows[1:])
        assert new.total_bytes()==expected  # seed counted once, rejected legacy retained
        f=FakeTransport();run(rows,new,f);assert not f.calls
        path=new.path('results',rows[2]);saved=path.read_bytes();x=json.loads(saved);x['attempt_number']=2
        path.write_text(json.dumps(x));denied(lambda:new.existing(rows[2]));path.write_bytes(saved)
        body=new.path('bodies',rows[0],'csv');saved=body.read_bytes();body.unlink()
        denied(lambda:new.existing(rows[0]));body.write_bytes(saved)
    return dict(nonzero_old_rejected_budget=True,no_seed_doublecount=True,resolution_mutations=3,no_seed_repeat=True)

def reason_and_close():
    x=trace(URLError(socket.gaierror(-2,'DNS fixture')))
    assert x['reason_type']=='socket.gaierror' and x['reason_errno']==-2
    raw='https://alice:PRIVATE@proxy.test/\nCookie: session=PRIVATE_A; auth=PRIVATE_B\nAuthorization: Bearer PRIVATE_C\x00'
    x=trace(URLError(raw));assert 'PRIVATE' not in x['reason_detail'] and '\n' not in x['reason_detail'] and '\x00' not in x['reason_detail']
    assert len(trace(URLError('x'*2000))['reason_detail'])<=300
    row=C.load_plan()[0];original=urllib.request.build_opener;closed=[]
    class Stream(io.BytesIO):
        status=200;url=C.url(row);headers={'Content-Type':'application/csv'}
        def close(self):closed.append(True);super().close()
    try:
        for kind in ('urlerror','http','incomplete'):
            stream=Stream(response(row)['body'])
            if kind=='incomplete':
                def broken_read(n):raise IncompleteRead(b'PARTIAL',4)
                stream.read=broken_read
            class Opener:
                def open(self,requested,timeout):
                    assert requested==C.url(row) and timeout==30
                    if kind=='urlerror':raise URLError(socket.gaierror(-2,'fixture'))
                    if kind=='http':raise HTTPError(requested,502,'fixture',stream.headers,stream)
                    return stream
            urllib.request.build_opener=lambda *a:Opener()
            t=object.__new__(HTTPTransport);t.allowed={C.key(row):dict(row=row)};t.plan={'controlled_retry_key':'different'}
            result=t(row)
            if kind=='urlerror':assert result['reason_type']=='socket.gaierror';stream.close()
            else:assert stream.closed
            if kind=='incomplete':assert result['body']==b'PARTIAL' and result['error']=='IncompleteRead'
    finally:urllib.request.build_opener=original
    return dict(structured_dns_reason=True,multicookie_redacted=True,controls_removed=True,resource_close=True)

def admission_bindings():
    import hashlib
    from . import admission as A,contract as R
    denied(lambda:HTTPTransport(None))
    with TemporaryDirectory(dir=R.HERE) as tmp:
        t=Path(tmp);old=A.REVIEW;A.REVIEW=t/'review.json';plan=load_plan()
        review=dict(passed=True,recovery_preparation_passed=True,network_collection_authorized=False,
            source_model_admission=False,predictor_admission=False,code_digest=R.code_digest(),
            recovery_plan_sha256=R.plan_sha(),old_seal_sha256=plan['old_seal_sha256'],
            original_failure_result_sha256=plan['original_failure_result_sha256'])
        try:
            A.REVIEW.write_text(json.dumps(review));grant=t/'grant.json'
            data=dict(scope=R.SCOPE,network_admission=True,source_model_admission=False,predictor_admission=False,
                original_request_plan_sha256=C.PLAN_SHA,recovery_plan_sha256=R.plan_sha(),
                old_seal_sha256=plan['old_seal_sha256'],original_failure_result_sha256=plan['original_failure_result_sha256'],
                controlled_retry_key=plan['controlled_retry_key'],max_new_network_attempts=1933,
                max_total_network_attempts=2303,code_digest=R.code_digest(),root_commit='1'*40,
                review_sha256=sha(A.REVIEW))
            def check(x,reader=None):
                grant.write_text(json.dumps(x))
                return A.authorize(grant,reader=reader or (lambda path,commit:(A.REPO/path).read_bytes()),
                    head='2'*40,contains=lambda commit,head:True)
            assert check(data)==data
            for k,v in [('network_admission',False),('network_admission',1),('source_model_admission',True),
                ('max_new_network_attempts',1934),('max_total_network_attempts',2304),
                ('controlled_retry_key','VIXCLS_2015-03-02'),('original_failure_result_sha256','bad'),
                ('old_seal_sha256','bad'),('code_digest','bad'),('review_sha256','bad')]:
                denied(lambda k=k,v=v:check({**data,k:v}))
            denied(lambda:check(data,reader=lambda path,commit:b'not-committed'))
        finally:A.REVIEW=old
    return 11
