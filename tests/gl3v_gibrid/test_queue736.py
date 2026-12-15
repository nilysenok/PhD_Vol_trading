from fractions import Fraction as F
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue736 as g


def test_replicas():
    p=[(0,0),(6,0),(0,6),(4,4),(1,1),(1,1),(3,3)]
    y=[F(42+5*x-3*z) for x,z in p]
    menu=g.hull(p,4)
    assert len(menu)>1 and len(menu)==len(set(t[0] for t in menu))
    assert all(g.dot(t,y)==y[4] for t in menu)
    assert g.dist(*g.spread(menu))==2
    assert g.dot(g.fixed(p,0),y)==y[0]
    assert g.dot(g.fixed(p[-1:]+p[:-1],0),y)!=y[0]


def test_clock():
    d=pd.date_range('2014-12-01',periods=90)
    days=d.to_numpy('datetime64[D]')
    frame=pd.DataFrame(np.random.default_rng(42).uniform(.1,1.,(len(d),17)),
                       columns=['IRAO']+list('ABCDEFGHIJKLMNOP'),index=d)
    frame.iloc[26,1]=np.nan
    s=days[24:]
    z=g.signal(frame.iloc[:-1],s)
    for t,day in enumerate(s):
        np.testing.assert_array_equal(g.signal(frame.iloc[:t+24],s[[t]]),z[[t]])
        changed=frame.copy()
        changed.iloc[t+24:]=0
        np.testing.assert_array_equal(g.signal(changed.iloc[:-1],s)[t],z[t])
    assert np.isnan(z[3:5]).all()
    assert np.isnan(z[(s>days[50])&(s<=days[74])]).all()
    assert np.isfinite(z[-1])
    with pytest.raises(ValueError):
        g.signal(frame,s)


def test_separate_mask():
    z=np.arange(30)
    r=(z[:,None]*np.arange(17)[None,:]+20.).astype(float)
    v=np.tile((np.datetime64('2015-03-01')+z)[:,None],(1,17))
    v[3,4]+=1
    r[:15,5]=np.nan
    data=g.sample(z,r,np.ones_like(r),v)
    with pytest.raises(ValueError):
        g.pool([data],np.datetime64('2015-03-29'))
    past=g.pool([data],np.datetime64('2015-04-01'))
    assert g.sloped(past)[3] is None
    n,last,shifted,own=g.sloped(past,5)
    assert n==30 and shifted==1 and last=='2015-03-30'
    assert own[5] is None and own[16]==16
    r[:,5]=1.e4
    assert g.sloped(g.sample(z,r,np.ones_like(r),v),5)[3]==own


def test_affine():
    z=np.arange(24)
    p=[(i,i*i%11) for i in range(17)]
    names=list('ABCDEFGHIJKLMNOPQ')
    menu,_=g.menus(p,names)
    v=np.tile((np.datetime64('2015-03-01')+z)[:,None],(1,17))
    r=z[:,None]*np.array([3*x+y for x,y in p])[None,:]+1
    data=g.sample(z,r,np.ones_like(r),v)
    cold=g.pool([],np.datetime64('2015-01-01'))
    rows,summary=g.study(names,menu,cold,data)
    assert summary['G']==0 and summary['E'] is None and summary['errP'] is None
    rows,summary=g.study(names,menu,data,data)
    assert summary['errP']==0 and summary['errW']>0 and summary['passedA']
    assert all(t['width'] is None for t in rows)
