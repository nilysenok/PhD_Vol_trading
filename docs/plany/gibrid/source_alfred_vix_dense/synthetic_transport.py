"""Mock stdlib streams/opener; no HTTP. IncompleteRead bytes must survive."""
from http.client import IncompleteRead
from urllib.error import HTTPError
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
from .contract import MAX_BODY,key,url
from .fixtures import rows
from .transport import HTTPTransport
from .storage import Ledger
from .driver import worker

class BrokenStream:
    def __init__(self,row,partial):
        self.status=200;self.url=url(row);self.headers={'Content-Type':'application/csv'}
        self.partial=partial
    def read(self,n):
        assert n==MAX_BODY+1
        raise IncompleteRead(self.partial,expected=17)
    def close(self):pass
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def run():
    row=rows(1)[0];original=urllib.request.build_opener;checked=0
    try:
        for status in (200,502):
            for partial in (b'observation_date,VIXCLS_',b'x'*(MAX_BODY+10)):
                class FakeOpener:
                    def open(self,requested,timeout):
                        assert requested==url(row) and timeout==30
                        stream=BrokenStream(row,partial)
                        if status==502:raise HTTPError(requested,status,'synthetic',stream.headers,stream)
                        return stream
                urllib.request.build_opener=lambda *args:FakeOpener()
                t=object.__new__(HTTPTransport);t.rows={key(row):row};t.admission={'synthetic':True}
                with TemporaryDirectory() as tmp:
                    ledger=Ledger(tmp);record=worker(row,ledger,t)
                    assert record['status_kind']=='REJECTED' and record['status']==status
                    assert record['headers']=={'Content-Type':'application/csv'}
                    body=(Path(tmp)/record['body']).read_bytes()
                    assert body==partial[:MAX_BODY+1] and record['bytes']==len(body)
                    assert record['partial_bytes_reported']==len(partial)
                    assert record['partial_sha256']==hashlib.sha256(partial).hexdigest()
                    assert record['partial_capture_capped']==(len(partial)>MAX_BODY+1)
                    assert 'IncompleteRead' in record['error']
                    assert ledger.existing(row)['status_kind']=='REJECTED'
                    assert record['observed_body_bytes']==len(partial) and ledger.total_bytes()==len(partial)
                    checked+=1
    finally:urllib.request.build_opener=original
    return dict(incomplete_read_cases=checked,http_error_partial_preserved=True,
                captured_partial_bounded=MAX_BODY+1,network_calls=0)
