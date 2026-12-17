"""Independent fake-opener HTTP lifetime, evidence and shared-budget tests."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from http.client import IncompleteRead
import json,threading
from ..source_alfred_bulk_civil import spec
from ..source_alfred_bulk_civil.http import Session
from ..source_alfred_bulk_civil.journal import Store
from .pure import denied


class Response:
    def __init__(self,body,url=None,status=200,partial=False,length=None):
        self.code=status;self.body=BytesIO(body);self.url=url or spec.url('VIXCLS')
        self.closed=False;self.partial=partial
        self.headers={'Content-Type':'application/zip','Set-Cookie':'DUMMY_PRIVATE_COOKIE'}
        if length is not None:self.headers['Content-Length']=str(length)
    def geturl(self):return self.url
    def read(self,n):
        if self.partial:raise IncompleteRead(b'PARTIAL',100)
        return self.body.read(n)
    def close(self):self.closed=True


class Opener:
    def __init__(self,response):self.response=response;self.calls=0
    def open(self,request,timeout):
        self.calls+=1;assert timeout==30 and not request.has_header('Authorization')
        return self.response


def run():
    with TemporaryDirectory() as tmp:
        t=Path(tmp)
        def fixture(name,response,reserve=spec.BATCH_RESERVE):
            root=t/name;store=Store(root);store.initialize();store.reserve('batch',reserve)
            opener=Opener(response);session=Session('VIXCLS',store,threading.Event(),opener)
            return store,session,opener
        for name,response,expected in (
            ('good',Response(b'123'),3),('partial',Response(b'',partial=True),7),
            ('oversize',Response(b'x'*(spec.ZIP_CAP+1)),spec.ZIP_CAP+1),
            ('length',Response(b'123',length=4),3),
            ('url',Response(b'123',url='https://evil.invalid/x'),0)):
            store,session,op=fixture(name,response)
            call=lambda:session.request('batch','post','POST',spec.url('VIXCLS'),b'public')
            if name=='good':call()
            else:
                try:call()
                except (AssertionError,IncompleteRead):pass
                else:raise AssertionError('bad transport admitted')
            assert response.closed and op.calls==1
            state=store.snapshot();assert state['requests']==1 and state['holds']['batch']['used']==expected
            public=json.loads((store.root/'http_results/post.json').read_text())
            assert public['bytes']==expected and 'DUMMY_PRIVATE_COOKIE' not in json.dumps(public)
            assert len((store.root/'local_raw/VIXCLS/post.body').read_bytes())==expected
        # Independent post302 reserve includes both body sentinels, without a retry.
        first=Response(b'abc',status=302);store,s,op=fixture('redirect',first)
        assert s.request('batch','post','POST',spec.url('VIXCLS'),b'public')['status']==302
        target='https://alfred.stlouisfed.org/download/DUMMY_PATH?token=DUMMY_VALUE'
        second=Response(b'zip',url=target);s.opener=Opener(second)
        s.request('batch','artifact','GET',target,artifact=True)
        assert first.closed and second.closed and store.snapshot()['requests']==2
        public=(store.root/'http_results/artifact.json').read_text()
        assert 'DUMMY_PATH' not in public and 'DUMMY_VALUE' not in public
    return dict(passed=True,mocked_requests=7,response_closed=True,partial_preserved=True,
        sentinel_counted=True,content_length_checked=True,public_cookie_token_redacted=True,HTTP_requests=0)
