from fractions import Fraction as F
import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid import queue737 as g


def test_partition():
    obs=[(j,(x,-x),{'C':F(x*2+10*j),'B':F(0)},(None,None)) for j in (0,1) for x in [j,j+2]]
    d=g.decompose(obs,'C',0)
    assert d['total']==d['inpart']+d['outpart'] and d['within']==2
    assert d['groups']==2 and d['rows']==4 and d['share']==F(4,5)
    parts,rows=g.study(obs,[{'a','b'},{'b'},{'c'},{'d'}])
    assert rows[-1]['dates']==4 and rows[-1]['undefined']==4
    assert rows[0]['changes']==0
    assert g.product([])[1]['C']['delta'] is None
    assert g.decompose(obs[:1],'C',0)['share'] is None


def test_effects():
    a=[int(i%2==0) for i in range(17)]
    b=[int(i%3==0) for i in range(17)]
    y=[(2+3*x+4*z)*10**9 for x,z in zip(a,b)]
    assert g.four(a,b,y)==0
    y=[v+2*10**9*x*z for v,x,z in zip(y,a,b)]
    assert g.four(a,b,y)==2
    beta=[1000000+1000*i for i in range(17)]
    _,_,response,_=g.make(a,b,[x*1000 for x in beta],beta)
    assert response['B']==1 and response['C']==F(126,125)
    assert g.four(a,a,y) is None


def test_boundaries():
    d=pd.date_range('2014-12-01',periods=90)
    days=d.to_numpy('datetime64[D]')
    table=pd.DataFrame(np.random.default_rng(42).uniform(.1,1.,(len(d),17)),
                       columns=['IRAO']+list('ABCDEFGHIJKLMNOP'),index=d)
    table.iloc[30,1]=np.nan
    s=days[24:]
    flags=g.flags(table.iloc[:-1],s)
    expected=g.prev.signal(table.iloc[:-1],s)
    np.testing.assert_array_equal(expected,[g.q.event(*x)['excess'] if x else np.nan for x in flags])
    for i in [0,7,30,55,64]:
        assert flags[i]==g.flags(table.iloc[:i+24],s[[i]])[0]
        changed=table.copy()
        changed.iloc[i+24:]=np.nan
        assert flags[i]==g.flags(changed.iloc[:-1],s)[i]
