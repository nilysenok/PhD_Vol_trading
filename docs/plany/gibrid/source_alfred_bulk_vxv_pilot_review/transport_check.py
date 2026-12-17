"""Independent fake-opener transport bounds/closure/redaction. No real requests."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from http.client import IncompleteRead
import json
from ..source_alfred_bulk_vxv_pilot import contract as C
from ..source_alfred_bulk_vxv_pilot.transport import Transport,Stop
from .pure import archive,denied


class Response:
    def __init__(self,body,url=C.URL,partial=False):
        self.code=200;self.body=BytesIO(body);self.url=url;self.closed=False;self.partial=partial
        self.headers={'Content-Type':'application/zip','Set-Cookie':'DUMMY_COOKIE_DO_NOT_PUBLISH'}
    def geturl(self):return self.url
    def read(self,n):
        if self.partial:raise IncompleteRead(b'PARTIAL',100)
        return self.body.read(n)
    def close(self):self.closed=True


class Opener:
    def __init__(self,response):self.response=response;self.calls=0
    def open(self,request,timeout):
        self.calls+=1;assert timeout==30
        assert not request.has_header('Authorization') and not request.has_header('User-agent')
        return self.response


def run():
    with TemporaryDirectory() as tmp:
        t=Path(tmp);good=archive();response=Response(good)
        op=Opener(response);transport=Transport(t/'one',op)
        result=transport.request('POST',C.URL,data=C.payload())
        assert response.closed and transport.total==len(good)==transport.log[0]['bytes']
        assert 'DUMMY_COOKIE' not in json.dumps(transport.log)
        assert (t/'one/1.body').read_bytes()==good
        assert 'DUMMY_COOKIE' in (t/'one/1.headers.json').read_text()
        # Unrequested final URL stops, and even failure closes/preserves evidence.
        response=Response(good,url='https://evil.invalid/file.zip');op=Opener(response);x=Transport(t/'final',op)
        denied(lambda:x.request('POST',C.URL,data=C.payload()));assert response.closed and op.calls==1
        # No read(0) false EOF when a valid ZIP prefix exactly exhausts aggregate room.
        response=Response(good+b'EXTRA');op=Opener(response);x=Transport(t/'limit',op)
        x.total=C.TOTAL_LIMIT-len(good)
        denied(lambda:x.request('GET',C.URL,artifact=True));assert response.closed and x.total<=C.TOTAL_LIMIT
        # Body sentinel is counted even when it rejects the response.
        response=Response(b'x'*(C.ZIP_LIMIT+1));op=Opener(response);x=Transport(t/'oversize',op)
        denied(lambda:x.request('GET',C.URL,artifact=True));assert x.total==C.ZIP_LIMIT+1 and response.closed
        response=Response(b'',partial=True);op=Opener(response);x=Transport(t/'partial',op)
        denied(lambda:x.request('POST',C.URL,data=C.payload()))
        assert x.total==7 and (t/'partial/1.body').read_bytes()==b'PARTIAL' and response.closed
        # Opaque artifact token path/query values never reach public transport log.
        url='https://alfred.stlouisfed.org/download/DUMMY_PATH_TOKEN?token=DUMMY_QUERY_TOKEN'
        response=Response(good,url=url);op=Opener(response);x=Transport(t/'token',op)
        x.request('GET',url,artifact=True)
        public=json.dumps(x.log);assert 'DUMMY_PATH_TOKEN' not in public and 'DUMMY_QUERY_TOKEN' not in public
        assert 'DUMMY_QUERY_TOKEN' in (t/'token/1.request.json').read_text()
    return dict(passed=True,mocked_requests=6,partial_preserved=True,response_closed=True,
        no_false_EOF=True,sentinel_counted=True,public_cookie_token_redacted=True,HTTP_requests=0)
