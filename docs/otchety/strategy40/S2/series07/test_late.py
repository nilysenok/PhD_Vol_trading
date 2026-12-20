"""Calendar boundaries and price limits for late orders."""
import numpy as np
import pandas as pd
from series04.test_holds import Scenario,example
from .at_open import mixed
from .evening import create


def test_end_of_year_execution_codes_and_charge_at_distant_dates():
    from .late import overlap,together
    from .verify_late import verify_intersection
    from book import matrices
    for delay in (0,1):
        p,x=example()
        p.days=pd.date_range('2018-12-31',periods=19)
        p.split=1
        cfg=Scenario(delay=delay)
        p.open[120,0,51+delay]=100.005
        rows=create(p,dict(C=x),51)
        a=mixed(p,rows,cfg,[('C',)])['C']
        d=mixed(p,create(p,dict(X=x),46),cfg,[('X',)])['X']
        assert a[0]['q'] and a[0]['buy']==51+delay
        cash=matrices(p,a,cfg)
        assert cash['active'][:,0].sum()==5 and cash['net'].sum()==a[0]['net']
        assert p.days[0].year!=p.days[4].year
        v=dict(**overlap(p,a,d),common=dict(X=1),price=together(p,a,d,cfg))
        assert v['price']['quote'][0]<0
        for day in (0,604,608,1500):
            a['day']=d['day']=day
            p.split=day+1
            verify_intersection(p,a,d,v,cfg)
            d['day']=day+4
            for diff in (-1,0,1):
                d['buy']=8+diff
                assert overlap(p,a,d)['shared']==overlap(p,d,a)['shared']==int(diff<0)
            d['buy']=46+delay
        for name,value,available in [('guard',101.,True),('no_open',np.nan,False),('filter',90.,True)]:
            p.present[120,0,51+delay]=available
            p.open[120,0,51+delay]=value
            if name=='filter':
                p.close[120,0,50]=np.nan
            w=mixed(p,create(p,dict(C=x),51),cfg,[('C',)])['C']
            assert w[0]['status']==name and w[0]['sell']==-1
            assert not w[0]['future_net'].any() and not w[0]['q']


def test_price_touch_precludes_the_whole_day_discount(monkeypatch):
    from . import rules317
    p,x=example()
    monkeypatch.setattr(rules317,'fall',lambda *args:x)
    p.open[120,0,1]=96.
    p.close[120,0,1:42]=98.
    p.close[120,0,45]=95.
    def selected():
        return ''.join(k for k,m in rules317.masks(p).items() if m[120,0])
    assert selected()=='ABU'
    p.close[120,0,42]=99.
    assert selected()=='AU'
    p.high[120,0,1:43]=99.
    assert selected()=='ACU'
    p.present[120,0,3]=False
    assert selected()=='U'


def test_last_completed_recovery_and_future_position(monkeypatch):
    from . import rules318
    from .verify_late import check_origins
    p,x=example()
    p.split=1
    prior=np.zeros_like(x)
    prior[120,0]=True
    hits={49:x}
    monkeypatch.setattr(rules318,'fall',lambda p,t,z:hits.get(t,np.zeros_like(x)))
    p.close[120,0,50]=99.
    p.close[119,0,50]=99.
    assert rules318.masks(p)['A'][120,0] and rules318.masks(p)['C'][120,0]
    hits[43]=prior
    assert rules318.masks(p)['B'][120,0]
    hits[46]=prior
    assert not rules318.masks(p)['B'][120,0]
    p.open[120,0,51]=99.
    rows=create(p,dict(A=x,X=x),51)
    b=mixed(p,rows,Scenario(),[('A','X')])
    for d,kind in ((0,1),(1,2),(4,0)):
        b['X']['day']=d
        z=rules318.origin(p,b['A'],b['X'])
        assert z['groups'][kind]==[1,0]
        check_origins(p,b['A'],b['X'],z)
