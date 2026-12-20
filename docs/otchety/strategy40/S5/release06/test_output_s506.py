"""Fake metadata only, no fixture or market directories."""
import pytest
import json
from release06 import output as r


def approval():
    return dict(mode='R',trial='01',round='S506',N=20978,decision='GO',calls=0,
                grant='1'*64,count='2'*64,audit='3'*64,method='4'*64,test='5'*64)


def test_ok():
    d=approval()
    assert r.approval(r.packed(d),d['method'])==d


@pytest.mark.parametrize('bad',[dict(mode='matrix'),dict(trial='02'),dict(round='S505'),
                        dict(calls=1),dict(calls=False),dict(N=20952),dict(N=20978.),
                        dict(method='6'*64),dict(decision='STOP'),dict(grant=''),dict(audit='x'*64),
                        dict(test=None),dict(count='0'*65),dict(extra='x')])
def test_act(bad):
    with pytest.raises(ValueError,match='approval'):
        r.approval(r.packed(dict(approval(),**bad)),'4'*64)


def test_methods(monkeypatch):
    monkeypatch.setattr(r.bound,'code',lambda:{'unbound':True})
    with pytest.raises(ValueError,match='frozen study'):
        r.code()


def test_memory_start(tmp_path,monkeypatch):
    log=tmp_path/'one.jsonl'
    monkeypatch.setattr(r,'TEST',log)
    monkeypatch.setattr(r,'TEMP',tmp_path.resolve())
    monkeypatch.setattr(r,'code',lambda:{'mock':True})
    def fail(mode):
        assert json.loads(log.read_bytes())['event']=='START' and mode=='cash'
        raise ValueError('bad source')
    monkeypatch.setattr(r.export,'study',fail)
    monkeypatch.setattr(r,'pack',lambda *args:pytest.fail('decoded'))
    with pytest.raises(ValueError,match='bad source'):
        r.memory('01')
    assert [json.loads(b)['event'] for b in log.read_bytes().splitlines()]==['START','ERROR']
    with pytest.raises(ValueError,match='reuse|unique rehearsal'):
        r.memory('01')


@pytest.mark.parametrize('field',['sha','bytes','rows','omitted','total','charged','used'])
def test_change(field):
    files={k:dict(sha='6'*64,bytes=100,rows=1) for k in r.export.ALL}
    end=dict(files=files,total=3000,charged=1000,used=2000)
    assert r.equivalent(files,end,1000,1000)['files']==38
    new={k:dict(v) for k,v in files.items()}
    if field in ('total','charged','used'):
        end[field]+=1
    elif field=='omitted':
        new.pop('adjustment')
    else:
        new['fronts'][field]=0
    with pytest.raises(ValueError):
        r.equivalent(new,end,1000,1000)


@pytest.mark.parametrize('key',['cash','matrix','positive','R'])
def test_no_input_without_correct_journal(key,monkeypatch):
    monkeypatch.setattr(r.bound,'checked_bytes',lambda path:b'changed')
    with pytest.raises(ValueError):
        r.issued(key,{})


@pytest.mark.parametrize('arg',['matrix','positive','cash','R_01'])
def test_wrong_run(arg):
    with pytest.raises(ValueError,match='R release'):
        r.run(arg,'01','3'*64)


@pytest.mark.parametrize('extra',[0,1])
def test_report_quota(extra):
    used=48*r.MIB
    one=[dict(event='SUCCESS',calls=0,total=used,charged=used)]
    if extra==0:
        assert r.release_limit(one,0,16*r.MIB,1)==64*r.MIB
    else:
        with pytest.raises(ValueError):
            r.release_limit(one,0,16*r.MIB+extra,1)
