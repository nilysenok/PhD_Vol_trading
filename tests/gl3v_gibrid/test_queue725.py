import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue725 as g


def setup_history():
    names=list('ABCDEFGHIJKLMNOPQ')
    d=pd.date_range('2014-10-01',periods=220)
    data=pd.concat([pd.DataFrame(dict(ticker=name,date=d,rv=np.arange(len(d))**2/1e6))
                   for name in names])
    s=d[d.year==2015].to_numpy('datetime64[D]')
    return names,data,s,np.exp(np.random.default_rng(42).normal(size=(len(s),17,3)))


def test_same_positions():
    names,p,s,x=setup_history()
    a,b,w=g.window(p,names,s,s,x)
    assert a[39:].all() and not a[:39].any()
    assert np.isnan(w[:,:,17:,3]).all()
    np.testing.assert_array_equal(b[39,0,:34],s[:34])
    assert b[39,0,-1]==s[38]
    assert b[39,0,101]==s[38]
    assert np.isnan(w[:39]).all()
    cold,_,_=g.price(a[:40],w[:40])
    for value in cold.values():
        np.testing.assert_array_equal(value[:39],1.)


def test_cut():
    names,p,s,x=setup_history()
    q=s[[70]]
    got=g.window(p,names,s,q,x)
    short=p[p.date<pd.Timestamp(q[0])]
    other=g.window(short,names,s[:70],q,x[:70])
    x[70:]=100
    p.loc[p.date>=pd.Timestamp(q[0]),'rv']=9000.
    alt=g.window(p,names,s,q,x)
    for a,b,c in zip(got,other,alt):
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(a,c)
    assert got[0].all()


def test_deletions():
    names,p,s,x=setup_history()
    except_four=p[(p.date!=pd.Timestamp(s[-3]))|~p.ticker.isin(names[1:5])]
    one=g.window(except_four,names,s,s[[-1]],x)
    assert one[0][0,0]
    except_five=except_four[(except_four.date!=pd.Timestamp(s[-3]))|(except_four.ticker!=names[5])]
    assert not g.window(except_five,names,s,s[[-1]],x)[0][0,0]


def test_pairs():
    z=np.arange(17.)
    x=np.stack((z,z,z),axis=-1)[None,:,:]
    v,stats=g.center(x)
    assert stats['freq']==1
    assert v['A']==8 and v['V']==8
    x[0,:,1]=z[::-1]
    _,stats=g.center(x)
    assert stats['freq']==0
    x[:]=2
    v,stats=g.center(x)
    assert stats['freq']==0
    assert all(value==2 for value in v.values())
    x[0,0,:]=np.nan
    with pytest.raises(ValueError):
        g.center(x)


def test_shape():
    x=np.exp(np.random.default_rng(5).normal(size=(10,17)))
    d,k=g.skew(x)
    np.testing.assert_allclose(g.skew(3*x-8)[0],3*d,atol=1.e-13)
    np.testing.assert_allclose(g.skew(-x)[0],-d,atol=1.e-13)
    v,_=g.center(np.stack([x,x,x],2))
    np.testing.assert_allclose(v['V'],v['N'],atol=1.e-13)
    np.testing.assert_allclose(v['A'],v['N'],atol=1.e-13)


def test_positive():
    names,p,s,x=setup_history()
    x[:]=1.e-20
    a,_,w=g.window(p,names,s,s[[-1]],x)
    rates,_,_=g.price(a,w)
    assert all(np.isfinite(v).all() and (v>0).all() for v in rates.values())
    assert len(g.MODELS)==14 and len(set(g.MODELS))==14


def test_before_first_issuance():
    names,p,s,x=setup_history()
    prefix=p[p.date<pd.Timestamp(s[0])]
    for prices in (None,x[:0]):
        cut=g.window(prefix,names,s[:0],s[:1],prices)
        full=g.window(p,names,s,s[:1],None if prices is None else x)
        for a,b in zip(cut,full):
            np.testing.assert_array_equal(a,b)
