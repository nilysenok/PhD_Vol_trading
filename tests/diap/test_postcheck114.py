"""Only generated frames. Reproduce the original strict error and reversible reader."""
import sys
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import postcheck114 as adapter
from postcheck114 import artifacts, Reader, boxed, COLUMNS


def example(root, flags=(True,False), dtype=object):
    n = len(flags)
    frame = pd.DataFrame(dict(ticker=['AFLT']*n,source_id=[str(i) for i in range(n)],
        bar=range(n),decision_time=pd.date_range('2019-01-08',periods=n),action=['source']*n,
        selected=pd.Series(flags,dtype=dtype),reason=['selected']*n))
    path = root/'decisions.parquet'
    record = artifacts.save_table(frame,path,root)
    return path,record,frame


def test_exact_reversible(tmp_path):
    p,r,f = example(tmp_path)
    with pytest.raises(ValueError,match='dtypes mismatch'):
        artifacts.verify_table(tmp_path,r)
    reader = Reader({p.resolve():('key',r)})
    with patch.object(artifacts,'pd',reader):
        actual = artifacts.verify_table(tmp_path,r)
    pd.testing.assert_frame_equal(f,actual,check_exact=True)
    assert artifacts.pd is pd and reader.seen['key']['reads']==1
    assert all(type(v) is bool for v in actual.selected)
    with pytest.raises(ValueError,match='dtypes mismatch'):
        artifacts.verify_table(tmp_path,r)


@pytest.mark.parametrize('bad',('null','int','text','dtype','sha','shape','name','extra','other_type','unbound'))
def test_fail_closed(tmp_path,bad):
    flags = {'null':[True,None],'int':[0,1],'text':['True','False']}.get(bad,[False,True])
    p,r,_ = example(tmp_path,flags,bool if bad=='dtype' else object)
    if bad=='sha':r['sha256']='0'*64
    if bad=='shape':r['rows']+=1
    if bad=='name':p=p.rename(tmp_path/'other.parquet')
    if bad=='extra':r['columns']=COLUMNS+['extra']
    if bad=='other_type':r['dtypes'][2]='float64'
    with pytest.raises(ValueError):
        if bad=='unbound':
            with patch.object(artifacts,'pd',Reader({})):
                artifacts.verify_table(tmp_path,r)
        else:
            boxed(p,r)
    assert artifacts.pd is pd


def test_fail_propagates(monkeypatch):
    monkeypatch.setattr(adapter,'bindings',lambda:({'author':'a','independent':'b'},{}))
    def stop(a,b):
        assert isinstance(artifacts.pd,Reader)
        raise ValueError('financial discrepancy')
    monkeypatch.setattr(adapter,'compare_saved',stop)
    with pytest.raises(ValueError,match='financial discrepancy'):
        adapter.postcheck()
    assert artifacts.pd is pd
