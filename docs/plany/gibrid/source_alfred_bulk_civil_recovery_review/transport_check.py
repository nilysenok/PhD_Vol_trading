"""Independent recovery transport tests, only fake openers and fake errors."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json,threading,urllib.error
from ..source_alfred_bulk_civil_review import transport_check as T
from ..source_alfred_bulk_civil_recovery.http import Session,sanitized_reason
from ..source_alfred_bulk_civil_recovery.journal import Store
from ..source_alfred_bulk_civil_recovery import spec


def run():
    with patch.object(T,'Session',Session),patch.object(T,'Store',Store):common=T.run()
    error=urllib.error.URLError('DUMMY_PRIVATE_REASON https://dummy.invalid/SECRET')
    reason=sanitized_reason(error)
    assert reason['exception_type']=='URLError' and reason['reason_type']=='str'
    assert len(reason['reason_text_sha256'])==64 and 'SECRET' not in json.dumps(reason)
    with TemporaryDirectory() as tmp:
        store=Store(Path(tmp));store.initialize();store.reserve('retry',spec.BATCH_RESERVE)
        class Opener:
            def open(self,request,timeout):raise error
        s=Session('VIXCLS',store,threading.Event(),Opener())
        try:s.request('retry','retry_POST','POST',spec.url('VIXCLS'),b'public')
        except urllib.error.URLError:pass
        else:raise AssertionError('URLError admitted')
        record=json.loads((store.root/'http_results/retry_POST.json').read_text())
        assert record['sanitized_reason']==reason and record['bytes']==0 and record['status'] is None
        assert 'SECRET' not in json.dumps(record) and store.snapshot()['stop'] is True
    assert spec.TOTAL_CAP==2*500001+21*(512000+16384+2)==12096108
    assert 648308+spec.TOTAL_CAP==12744416 and 10+spec.REQUEST_CAP==54
    return dict(passed=True,common_transport=common,new_sanitized_reason=True,
        no_network=True,new_byte_cap=12096108,combined_byte_cap=12744416,
        new_request_cap=44,combined_request_cap=54)


if __name__=='__main__':print(run())
