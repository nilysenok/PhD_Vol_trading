"""Only generated temporary files. Old reader remains unchanged."""
import hashlib
from pathlib import Path
import shutil
import sys
import numpy as np
import pandas as pd
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import archive_prefix_r as m
from c104_artifacts import verify_table


def sample(i):
    n = 40000
    return pd.DataFrame(dict(raw=np.random.default_rng(42).normal(size=n),
        position=(np.arange(n)%i==0).astype(float)))


def location(root,i):
    target = root/str(i)
    target.mkdir()
    return target/'positions.parquet'


@pytest.mark.parametrize('size',[1,65536,70000,150002,250000])
def test_changed_blocks(tmp_path,size):
    source = tmp_path/'old'
    data = bytes([5])*150002
    source.write_bytes(data)
    other = tmp_path/'new'
    other.write_bytes(data)
    payload = (data+bytes(size))[:size]
    if size>65536:
        payload = payload[:65536]+b'X'+payload[65537:]
    m.difference(other,source,payload)
    assert source.read_bytes()==data and other.read_bytes()==payload


@pytest.mark.parametrize('support',[True,False])
def test_reader_and_independent_copy(tmp_path,monkeypatch,support):
    def duplicate(src,dst):
        if not support:return False
        with src.open('rb') as s,dst.open('xb') as f:shutil.copyfileobj(s,f)
        return True
    monkeypatch.setattr(m,'clone',duplicate)
    w = m.PositionsWriter(tmp_path)
    for i in [3,5,7]:
        path = location(tmp_path,i)
        record = w.write(sample(i),path)
        with pytest.raises(FileExistsError):w.write(sample(i),path)
        pd.testing.assert_frame_equal(verify_table(tmp_path,record),sample(i))
    assert w.copies==(2 if support else 0)
    assert w.written < w.total*.6 if support else w.written==w.total
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path/'3/positions.parquet'),sample(3))


def test_real_clone_and_fault(tmp_path):
    w = m.PositionsWriter(tmp_path)
    one,two = location(tmp_path,1),location(tmp_path,2)
    a = w.write(sample(2),one)
    b = w.write(sample(13),two)
    print('prefix',w.copies,w.total,w.written)
    assert one.stat().st_nlink==two.stat().st_nlink==1 and not one.samefile(two)
    assert a['sha256']!=b['sha256']
    pd.testing.assert_frame_equal(verify_table(tmp_path,b),sample(13))
    one.write_bytes(b'changed')
    with pytest.raises(ValueError):w.write(sample(4),location(tmp_path,3))
    assert hashlib.sha256(two.read_bytes()).hexdigest()==b['sha256']


def test_reject_links(tmp_path):
    src = tmp_path/'initial'
    src.write_bytes(b'untouched')
    alias = tmp_path/'copy'
    alias.symlink_to(src)
    for path in (src,alias):
        with pytest.raises(ValueError):m.difference(path,src,b'changed')
    assert src.read_bytes()==b'untouched'
