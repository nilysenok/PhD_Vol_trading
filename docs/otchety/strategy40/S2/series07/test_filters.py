"""Synthetic observed-volume decisions."""
import numpy as np
from series04.test_holds import Scenario,example


def test_recent_volumes_never_use_current_or_future_trades():
    from .rules319 import filters
    p,x=example()
    p.volume[115:120,0,51]=200000.
    p.volume[115:120,0,8]=300000.
    for value in (0.,1.,1.e8,np.nan):
        p.volume[120:,0,:]=value
        a=filters(p)
        assert all(w[120,0] for w in a.values())
    p.present[110:120,0,8]=False
    a=filters(p)
    assert a['A'][120,0] and not a['B'][120,0] and a['C'][120,0]
    p.present[80:120,0,51]=False
    assert not any(w[120,0] for w in filters(p).values())


def test_sector_uses_only_other_names_and_actual_slot(monkeypatch):
    from . import rules320 as rule
    from .at_open import mixed
    from .evening import create
    p,x=example()
    p.split=1
    j=next(iter(rule.OTHERS))
    other,=rule.OTHERS[j]
    assert other!=j
    u=np.zeros_like(x)
    u[120,j]=True
    monkeypatch.setattr(rule,'fall',lambda *args:u)
    p.close[120,j,48:51]=99.
    p.close[120,j,50]=98.
    p.market[120,48,3]=99.
    p.close[120,other,50]=101.
    p.open[120,j,51]=98.
    assert all(v[120,j] for v in rule.filters(p,rule.calendar(p)).values())
    orders=create(p,dict(A=u),51)
    a=mixed(p,orders,Scenario(),[('A',)])['A']
    p.open[124,other,8]=102.
    n,z=rule.sector(p,a)
    assert n[0]==1 and abs(z[0,0]-a['net'][0]/100+z[0,1]*.02)<1.e-6
    p.open[124,j,8]=1.
    assert np.array_equal(rule.sector(p,a)[1],z)
    p.open[124,other,8]=np.nan
    assert rule.sector(p,a)[0][0]==0 and rule.calendar(p)[120,j]
    p.close[120,other,20]=np.nan
    assert not rule.calendar(p)[120,j]


def test_recent_ordinary_count_and_binding_first_order():
    from .rules321 import counts,select
    from .evening import create
    from .at_open import mixed
    from dataclasses import replace
    p,x=example()
    y=np.tile(np.arange(len(x))[:,None]%7*.001,(1,17))
    y[120,:2]=-1.
    raw,n,m=counts(y,np.isfinite(y))
    assert n[120]==2 and m[120]==0
    y[120,2:]=-1.
    raw,n,m=counts(y,np.isfinite(y))
    assert n[120]==17 and m[120]==0
    a=select(p,raw,n,m,y)
    assert np.flatnonzero(a['A'][120]).tolist()==[0]
    rules=create(p,dict(A=raw,U=raw),51)
    rules['A']=replace(rules['A'],accept=a['A'])
    p.open[120,0,51]=102.
    b=mixed(p,rules,Scenario(),[('A','U')])
    assert b['A'][0]['status']=='guard' and b['A'][1]['status']=='filter' and b['U'][1]['q']>0


def test_discount_is_measured_after_costs_and_stable_ties(monkeypatch):
    from . import rules322 as model
    from .evening import create
    from .at_open import mixed
    p,x=example()
    p.split=1
    monkeypatch.setattr(model,'fall',lambda *args:x)
    p.close[120,0,50]=99.99
    p.close[120,0,6]=102.
    for price in (99.,100.):
        p.open[120,0,51]=price
        u,a=model.levels(p)
        assert u[120,0] and a['A'][120,0] and a['C'][120,0] and not a['B'][120,0]
        assert model_value(p,'A')==model_value(p,'C')==100.
        rows=create(p,dict(A=x),51)
        b=mixed(p,rows,Scenario(),[('A',)])
        r=model.differences(p,'A',b['A'],Scenario())
        assert r['vanished'][0]==int(price==100.)


def model_value(p,k):
    return p.pricing[k,120,0]
