import pandas as pd
import numpy as np
import pytest
from models_v2.gl3v.gibrid.krug501_503 import split,parts,moment


def panel():
    x = pd.MultiIndex.from_product([range(17),range(8)],names=['ticker','date']).to_frame(index=False)
    return x.assign(tp=x.date+2,state=x.ticker%4,rv=2.,C=1.,M=1.,D=.5,w=.5,
                    L=1.,f_harj=2.,H152_P22=2.)


def test_separation():
    p = panel()
    j = (p.ticker<5+p.date%2).astype(float).to_numpy()
    r,i,s = parts(p,j)
    np.testing.assert_allclose(r+i+s,1.)
    assert (i>0).sum()==20 and (s>0).sum()==24
    with pytest.raises(ValueError):
        parts(p,j+3)


def test_known():
    p = panel()
    g = (p.date%2).to_numpy()
    j = (p.ticker<5+g).to_numpy(float)
    ref = split(p,j,g,g)
    for t in range(8):
        q = p.copy()
        q.loc[p.tp>=t,'rv'] = 9999.
        b = split(q,np.where(p.tp>=t,999.,j),g,g)
        for k,r in ref.items():
            name = 'H502_'+k
            ix = p.date==t
            np.testing.assert_array_equal(b[k].loc[ix,name],r.loc[ix,name])
            if t<=2:
                np.testing.assert_array_equal(r.loc[ix,name],2.)
            np.testing.assert_allclose(r[name],.5+1.5*(r.x1+r.x2+r.x3))


def test_partial_pool():
    p = panel()
    y = (p.ticker==0).to_numpy(float)
    a = moment(p,y,p.ticker%2)
    assert a[3]==pytest.approx((1+17*(1+17/34)/26)/18)
    assert (moment(p,y,0,mask=y<0)==0).all()
