"""No calls to the external data loader. Use a single invented row and a private log."""
from datetime import date
import os
import pytest
from series10 import access as a
from series10.registry import rows,sheet,FOLDER
from k12dev import TEMP
from tempfile import TemporaryDirectory
from pathlib import Path


class Fake:
    def __init__(self,fail=None):
        self.fail=fail
        self.calls=0

    def spec(self,key):
        return {key:'sample'}

    def load(self,key,gate):
        assert gate(self.spec(key)) is True
        self.calls+=1
        if self.fail=='mutate':
            self.change()
        if self.fail!='once':
            gate({} if self.fail=='scope' else self.spec(key))
        return lambda day:(day,key)


def test_declared_families_and_primary_keys():
    for n in range(418,458):
        c,p=a.clock_for(n)
        assert bool(p)==(n<=437 or n==448)
        if n==418:
            assert list(p)==['usd']
    r=list(rows(418).values())
    assert len(r)==626 and sum(x[0]=='screen' for x in r)==76
    assert [x[2] for x in r if x[-1]=='primary']==['AT','BT','CT']
    assert sheet(418)==(FOLDER/'VIEWS418.csv').read_text()


@pytest.mark.parametrize('bad',[None,'pid','role','once','scope','code','mutate','closed'])
def test_clock_lifetime_and_incomplete_checks(bad):
    with TemporaryDirectory(dir=TEMP) as path:
        log=Path(path)/'fake.jsonl'
        c=Fake(bad)
        c.change=lambda:a.append(log,'synthetic','ERROR')
        data=a.append(log,'synthetic','START',pid=os.getpid()+int(bad=='pid'),
                      role='test' if bad=='role' else 'screen',code={'a':1},
                      external={k:c.spec(k) for k in ('usd','metals')},calendar=a.CALENDAR)
        if bad=='closed':
            c.change()
        def load():
            return a.obtain(c,log,data,lambda:{'a':2 if bad=='code' else 1})
        if bad:
            with pytest.raises(ValueError):
                load()
            assert c.calls==int(bad in ('once','scope','mutate'))
        else:
            d=date(2018,1,1)
            views=load()
            assert [v(d) for v in views.values()]==[(d,'usd'),(d,'metals')]
            c.change()
            with pytest.raises(ValueError):
                views['usd'](d)


def test_synthetic_attempt_handoffs(monkeypatch):
    from types import SimpleNamespace
    with TemporaryDirectory(dir=TEMP) as path:
        root=Path(path)
        repo=root/'test'
        repo.mkdir()
        (repo/'VIEWS418.csv').write_text(sheet(418))
        for name,value in [('FOLDER',repo),('TEMP',root),('LOG',repo/'journal.jsonl'),
                           ('DEVELOPMENT',{}),('sources',lambda _:['VIEWS418.csv'])]:
            monkeypatch.setattr(a,name,value)
        fake=Fake()
        monkeypatch.setattr(a,'clock_for',lambda n:(fake,{'usd':fake.spec('usd')}))
        monkeypatch.setattr(a,'subprocess',SimpleNamespace(DEVNULL=None,run=lambda *args,**kw:SimpleNamespace(returncode=0)))
        with a.attempt(418,'screen','s418fake') as (output,views,prior):
            assert not prior
            (output/'prediction').write_text('invented')
        with a.attempt(418,'run','r418fake') as (output,views,prior):
            assert prior['screen']==root/'s418fake'
            assert (prior['screen']/'prediction').read_text()=='invented'
            (output/'summary').write_text('invented')
        with a.attempt(418,'audit','v418fake','r418fake') as (output,views,prior):
            assert prior==dict(screen=root/'s418fake',run=root/'r418fake')
            assert (prior['run']/'summary').read_text()=='invented'
        assert fake.calls==3
