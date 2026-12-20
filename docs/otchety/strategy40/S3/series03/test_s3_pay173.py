import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pytest
import paylock173 as lock
from payfields173 import components,fraction,difference
from livecheck3 import market,data


def test_known():
    d = market()
    g = data(d)
    raw = g['div']
    raw[12,0] = raw[18,1] = 4.
    known = np.zeros_like(raw)
    known[12,0] = 3.
    g['known'] = known
    clean = lock.confirmed(g,raw,known)
    assert clean['div'][12,0]==3 and clean['div'][18,1]==0
    assert raw[12,0]==4 and raw[18,1]==4
    with pytest.raises(AssertionError):
        lock.confirmed(g,known,known)
    assert difference(np.array([1.,np.nan,2.]),np.array([2.,np.nan,np.nan]))==2


def test_service_no_ledger(monkeypatch):
    d = market()
    g = data(d)
    g.update(right=np.zeros_like(g['k']),month=np.arange(len(g['k']))//90,
             h=g['c'].copy(),l=g['c'].copy())
    g['right'][90:,:3] = True
    g['div'][150,1] = 1.
    monkeypatch.setattr(lock.money,'ledger',lock.forbidden)
    for n,key in ((134,'C'),(135,'A'),(136,'A'),(137,'A'),(1,'A'),(147,'C')):
        for lag in ((1,1),(2,2)):
            out = fraction(n,key,g,lag)
            assert np.array_equal(out['held'],out['weight']>0)


def test_refuse_unregistered(monkeypatch):
    monkeypatch.setattr(lock.r,'load',lock.forbidden)
    with TemporaryDirectory(dir=lock.s.ROOT) as folder:
        root = Path(folder)
        monkeypatch.setattr(lock,'ROOT',root)
        run = root/'01'
        run.mkdir()
        with (run/'journal.jsonl').open('x') as log:
            with pytest.raises(ValueError):
                lock.load(log,run)
            print('{"event":"STOP"}',file=log,flush=True)
            with pytest.raises(ValueError):
                lock.load(log,run)
        with pytest.raises(ValueError):
            lock.load(log,run)


def test_no_effect_before_known_close():
    d = market()
    g = data(d)
    g.update(right=np.zeros_like(g['k']),month=np.arange(len(g['k']))//90,
             h=g['c'].copy(),l=g['c'].copy())
    g['right'][90:,:3] = True
    g['k'][90:162,:3] = True
    t = 126
    assert np.isfinite(g['o'][t,:3]).all()
    changed = dict(g,div=g['div'].copy())
    changed['div'][t,:3] = 100
    for n,key in ((134,'A'),(134,'B'),(134,'C'),(135,'A'),(135,'B'),
                  (136,'A'),(136,'B'),(136,'C'),(137,'A'),(1,'A'),(147,'C')):
        a,b = (fraction(n,key,x,(1,1)) for x in (g,changed))
        for k in a:
            limit = t+int(k!='orders')
            np.testing.assert_array_equal(a[k][:limit],b[k][:limit],err_msg=f'{n}{key} {k}')
