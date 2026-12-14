"""C113 adapter qualification on generated Parquet metadata, never actual archives."""
import json
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
import c113_read_support as reader
from c113_metadata import NAMES
from c104_artifacts import durable_json, file_sha, save_table


def make_archive(root, role, hashes):
    folder = root/'data/run'/('diap_c112_'+role+'_01')/'selected'
    folder.mkdir(parents=True)
    data = pd.DataFrame(dict(ticker=NAMES*2, vremya=[pd.Timestamp('2014-01-02 11:00')]*17+
        [pd.Timestamp('2015-07-01 11:00')]*17, zapret_div=False, hidden='not a projected field'))
    common = data.assign(den=data.vremya.dt.normalize(),A20=float('nan'),Q0=float('nan'),
                         A20_defined=False,Q0_defined=False)
    native = data.assign(volume=100.,source_ready=False)
    artifacts = {k:save_table(t,folder/(k+'.parquet'),folder)
                 for k,t in zip(reader.COLUMNS,(data,native,common))}
    log = folder/'lifecycle.jsonl'
    for s in ('S5','S6'):
        path = folder/(s+'.json')
        name = 'C112:'+s+'-1'
        durable_json(path,dict(name=name,attempt_id=s,views=dict(primary=dict(artifacts=artifacts))))
        durable_json(log,dict(name=name,attempt_id=s,status='SUCCESS',manifest=path.name),append=True)
        hashes[str(path.relative_to(root))] = file_sha(path)
    hashes[str(log.relative_to(root))] = file_sha(log)
    return folder


def setup_fake(tmp_path, monkeypatch):
    hashes = {}
    folders = [make_archive(tmp_path, role, hashes) for role in ('independent','author')]
    monkeypatch.setattr(reader,'ROOT',tmp_path)
    monkeypatch.setattr(reader,'approved',lambda *args:hashes)
    return folders


def run(out):
    return reader.execute(out,'abc','test','ROOT_GO_C113_METADATA_abc')


def test_projection(tmp_path,monkeypatch):
    setup_fake(tmp_path,monkeypatch)
    original = pd.read_parquet
    calls = []
    def checked(*args, **kwargs):
        assert kwargs['columns'] in reader.COLUMNS.values()
        frame = original(*args,**kwargs)
        assert len(frame)==17 and list(frame)==kwargs['columns']
        calls.append(1)
        return frame
    monkeypatch.setattr(pd,'read_parquet',checked)
    out = tmp_path/'result'
    summary = run(out)
    assert len(summary)==4 and all(v['N']==0 for v in summary.values())
    assert len(calls)==24
    log = list(map(json.loads,(out/'lifecycle.jsonl').read_text().splitlines()))
    assert [x['status'] for x in log]==['START','SUCCESS']*8
    with pytest.raises(FileExistsError):run(out)


@pytest.mark.parametrize('bad',['positions.parquet','source_native.parquet','source_common.parquet','S5.json','lifecycle.jsonl'])
def test_changed_artifacts(tmp_path,monkeypatch,bad):
    directory,_ = setup_fake(tmp_path,monkeypatch)
    with (directory/bad).open('ab') as stream:stream.write(b'X')
    out = tmp_path/'result'
    with pytest.raises(ValueError):run(out)
    log = list(map(json.loads,(out/'lifecycle.jsonl').read_text().splitlines()))
    assert [x['status'] for x in log]==['START','ERROR']
    assert not (out/'result.json').exists()


def test_no_july_if_valid(tmp_path,monkeypatch):
    monkeypatch.setattr(reader,'approved',lambda *args:{})
    def fixture(role,strategy,cutoff,hashes):
        assert cutoff.month==1
        return dict(support=dict(status='VALID',N=1000,counts={'SELECTED':1000}))
    monkeypatch.setattr(reader,'read',fixture)
    assert len(run(tmp_path/'result'))==2


def test_permission(tmp_path):
    with pytest.raises(PermissionError):reader.execute(tmp_path/'no','a','b','wrong')
    assert not (tmp_path/'no').exists()
