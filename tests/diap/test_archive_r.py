"""Only temporary generated files for the future R serializer."""
from pathlib import Path
import sys
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import archive_r as ar
from c104_artifacts import verify_table, RunStore


def sample():
    return pd.DataFrame(dict(ticker=['A','B'],net=[1e-14,-.003],
        timestamp=pd.date_range('2019-01-01',periods=2,freq='10min'),ok=[False,True],
        bars=[2**60+1,2**60-1],stats=[str(2**90),'']))


@pytest.mark.parametrize('fallback',[False,True])
def test_unique_and_isolated(tmp_path,monkeypatch,fallback):
    writer = ar.TableWriter(tmp_path)
    if fallback:
        monkeypatch.setattr(ar,'clone',lambda *args:False)
    x,y = tmp_path/'x',tmp_path/'y'
    a = writer.write(sample(),x)
    b = writer.write(sample(),y)
    assert a['sha256']==b['sha256'] and x.stat().st_ino!=y.stat().st_ino
    assert x.stat().st_nlink==y.stat().st_nlink==1
    for r in (a,b):
        pd.testing.assert_frame_equal(sample(),verify_table(tmp_path,r),check_exact=True)
    with pytest.raises(FileExistsError):
        writer.write(sample(),x)
    y.write_bytes(b'changed')
    with pytest.raises(ValueError):
        verify_table(tmp_path,b)
    verify_table(tmp_path,a)


def test_tampering(tmp_path):
    writer = ar.TableWriter(tmp_path)
    p = tmp_path/'prior'
    writer.write(sample(),p)
    p.write_bytes(b'changed')
    with pytest.raises(ValueError):
        writer.write(sample(),tmp_path/'follow')
    assert not (tmp_path/'follow').exists()


def test_not_identical_and_other_run(tmp_path,monkeypatch):
    x,y = ar.TableWriter(tmp_path),ar.TableWriter(tmp_path)
    monkeypatch.setattr(ar,'clone',lambda *args:pytest.fail('not identical or other writer'))
    a = x.write(sample(),tmp_path/'a')
    b = x.write(sample().assign(net=[1e-13,-.003]),tmp_path/'b')
    c = y.write(sample(),tmp_path/'c')
    assert a['sha256']!=b['sha256'] and a['sha256']==c['sha256']


def test_mixin_and_schema(tmp_path):
    class Demo(ar.CompactViews,RunStore):
        pass
    d = Demo(tmp_path/'run',dict(synthetic=True))
    data = {k:sample() for k in ('positions','events','trades','ledger','dni')}
    data['empty'] = sample().iloc[:0]
    records = d.save_views(d.root,dict(views=dict(primary=dict(tables=data))))['primary']['artifacts']
    for k,item in records.items():
        pd.testing.assert_frame_equal(data[k],verify_table(d.root,item),check_exact=True)
    with pytest.raises(ValueError):
        d.save_views(d.root,dict(views=dict(other=dict(tables={}))))


def test_outside_run_rejected_before_mkdir(tmp_path):
    class Demo(ar.CompactViews,RunStore):
        pass
    d = Demo(tmp_path/'run',dict(synthetic=True))
    with pytest.raises(ValueError):
        d.save_views(tmp_path,dict(views=dict(extra=dict(tables={}))))
    assert not (tmp_path/'extra').exists()
