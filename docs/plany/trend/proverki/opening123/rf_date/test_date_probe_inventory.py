"""Prepared fake main boundary: exact inventory, not merely equal count."""
from pathlib import Path
from types import SimpleNamespace
import pytest
from test_date_probe_access import probe


@pytest.mark.parametrize('match',[False,True])
def test_exact_inventory_boundary_before_any_CSV_probe(probe,monkeypatch,tmp_path,match):
    expected=['/tmp/rf_fake/a.csv','/tmp/rf_fake/b.csv']
    substituted=expected if match else ['/tmp/rf_fake/a.csv','/tmp/rf_fake/changed.csv']
    listing=tmp_path/'exact_csv_paths.txt';listing.write_text('\n'.join(expected)+'\n')
    calls=[]
    class ReachedApprovedProbe(Exception):pass
    class FakePath(type(Path())):
        # Identity paths are intentional here: TMP alias has its own separate test.
        def resolve(self,*a,**kw):return self
        def exists(self):return str(self)==str(listing) or str(self) in substituted
        def stat(self,*a,**kw):
            if str(self)==str(listing):return Path(str(self)).stat(*a,**kw)
            assert str(self) in substituted,'unexpected stat outside fake CSV set'
            return SimpleNamespace(st_size=100,st_mtime_ns=1,st_ctime_ns=1,st_ino=1,st_dev=1)
    def forbidden(*a,**kw):
        calls.append(True)
        if match:raise ReachedApprovedProbe('matching inventory accepted, no file reads')
        raise AssertionError('CSV probe reached before exact inventory validation')
    monkeypatch.setattr(probe,'EXPECTED',2)
    # Proposed metadata-only API, supplied to old main as a behavior probe too.
    monkeypatch.setattr(probe,'PATH_LIST',listing,raising=False)
    monkeypatch.setattr(probe,'inventory',lambda:substituted)
    monkeypatch.setattr(probe,'Path',FakePath);monkeypatch.setattr(probe,'probe_file',forbidden)
    monkeypatch.setattr('sys.argv',['probe','--go','--output','/tmp/rf_fake_result.json'])
    if match:
        with pytest.raises(ReachedApprovedProbe):probe.main()
        assert calls==[True]
    else:
        with pytest.raises((SystemExit,ValueError,probe.StopProbe)):probe.main()
        assert calls==[]
