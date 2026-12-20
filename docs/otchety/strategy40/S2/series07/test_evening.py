"""Synthetic calendars and paired execution."""
import numpy as np
from series04.test_holds import Scenario,example
from .at_open import mixed


def test_peer_is_reserved_even_when_the_other_name_is_not_filled():
    from .rules314 import pair,build
    for px in (101.,100.):
        p,x=example()
        x[121,2]=True
        p.close[120,0,45]=99.
        p.close[121,2,45]=98.
        strong=np.zeros_like(x)
        strong[120:122,1]=True
        c,u=pair(p,x,strong)
        assert np.argwhere(c).tolist()==[[120,0]] and np.argwhere(u).tolist()==[[120,1]]
        orders=build(p,dict(C=c,U=u))
        p.open[120,0,46]=px
        p.volume[:120,1,46]=10000.
        b=mixed(p,orders,Scenario(),[('C','U')])
        a,v=b['C'][0],b['U'][0]
        assert a['pair_id']==v['pair_id']==1 and (a['mate'],v['mate'])==(1,0)
        assert a['limit']==v['limit']==10000000 and v['q']>0
        assert a['status']=='guard' and a['q']==0 and a['posted']==1004
        p.open[120,0,46]=99.
        filled=mixed(p,orders,Scenario(),[('C','U')])['C'][0]
        assert filled['q']==a['posted'] and filled['guard']==a['guard']


def test_laggard_ranking_prior_closes_and_disjoint_intraday_cash():
    from .rules315 import groups,overlap
    from .evening import create
    p,x=example()
    p.split=1
    assert np.flatnonzero(groups(p)[0][0][120]).tolist()==list(range(8))
    p.close[120,0,45]=200.
    assert groups(p)[0][0][120,0]
    p.close[120,0,45]=100.
    x[121,0]=True
    h=x.copy()
    h[120,0]=False
    h[122,0]=True
    rows=create(p,dict(A=x,H=h),short='H')
    b=mixed(p,rows,Scenario(),[('A',),('H',)])
    a,y=b['A'],b['H']
    assert len(a)==len(y)==1 and y[0]['sell']==62 and a[0]['sell']==224
    assert overlap(p,a,y)['shared']==1
    y['day']=4
    y['buy']=8
    assert overlap(p,a,y)['shared']==0
    y['buy']=7
    assert overlap(p,a,y)['shared']==1
    for first in (604,608,1500):
        a['day']=first
        y['day']=first+4
        y['buy']=7
        assert overlap(p,a,y)['shared']==1
        y['buy']=8
        assert overlap(p,a,y)['shared']==0
