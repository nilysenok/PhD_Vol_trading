"""Empty package, exact inverse transform and invented stopped pytest event."""
from pathlib import Path
import pytest
from s507 import check,external,recovery
from s507.storage import digest,packed


@pytest.mark.parametrize('name',recovery.FORMER)
def test_exact_prior_source(name):
    raw=(recovery.FOLDER/name).read_bytes()
    assert digest(recovery.original(name,raw))==recovery.FORMER[name]
    with pytest.raises(ValueError):
        recovery.original(name,raw+b'# unapproved\n')


def test_empty_package():
    import s507
    assert Path(s507.__file__)==recovery.FOLDER/'__init__.py'
    assert list(s507.__path__)==[str(recovery.FOLDER)]
    assert Path(s507.__file__).read_bytes()==b''
    assert recovery.ZERO==digest(b'')
    assert check.expected()['stop']==recovery.STOP
    assert check.expected()['package']==recovery.ZERO
    assert check.smoke.__name__=='s507.smoke'


def synthetic_stop():
    msg='import file mismatch s507/test_groups_s507.py audit07/test_groups_s507.py'
    return [
        dict(status='START',calls_R=0,mode='SYNTHETIC',version='01',expected={'fake':1}),
        dict(status='BOUND',calls_R=0,sources={'files':{'fake':'example'}}),
        dict(status='TEST',calls_R=0,test='pytest',exit=2,output=msg,digest=digest(msg.encode())),
        dict(status='ERROR',calls_R=0,reason="ValueError('tests')")]


@pytest.mark.parametrize('change',[None,'reason','pin','exit','output','order','version','calls','hash'])
def test_stop_receipt(monkeypatch,change):
    rows=synthetic_stop()
    if change=='reason':
        rows[-1]['reason']='error'
    if change=='pin':
        rows[0]['expected']={}
    if change=='exit':
        rows[2]['exit']=1
    if change=='output':
        rows[2]['output']='no failure'
    if change=='order':
        rows.append(dict(status='CONTROL',calls_R=0))
    if change=='version':
        rows[0]['version']='02'
    if change=='calls':
        rows[2]['calls_R']=1
    data=b''.join(map(packed,rows))
    monkeypatch.setattr(recovery,'STOP',digest(data) if change!='hash' else '0'*64)
    if not change:
        assert recovery.stopped(data,{'fake':1})==rows[1]['sources']
    else:
        with pytest.raises(ValueError):
            recovery.stopped(data,{'fake':1})
