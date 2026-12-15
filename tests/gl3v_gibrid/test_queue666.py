from itertools import product
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue666 as g, screen666 as s


def test_masks():
    a,c=g.synthetic()
    assert [r['design'] for r in a]==['fixed','visible','hidden']
    assert all(r['truth']==9/17 for r in a)
    assert all(r['max_gap']==0 and r['brier_v']<r['brier_w'] for r in a[:2])
    assert a[2]['max_gap']>0
    assert all(r['truth']==r['v'] for r in c if r['design']!='hidden')


def test_limits():
    for u in range(17):
        for k in range(17-u):
            v,w=g.chance(k,u)
            assert int(k>=8)<=min(v,w)<=max(v,w)<=int(k+u>=8)
    with pytest.raises(ValueError):
        g.chance(7,10)


@pytest.mark.parametrize('m',[0,1,3,6])
def test_joint(m):
    for k in range(18-m):
        x=np.array([[-1]*m+[1]*k+[0]*(17-k-m)])
        t,b=g.votes(x)
        cases=np.array([list(r)+x[0,m:].tolist() for r in product((0,1),repeat=m)])
        B=(cases.sum(axis=1,keepdims=True)-cases>=8)
        r=(B&(cases==0)).sum(axis=1)
        assert b['joint_lo'][0]==r.min() and b['joint_hi'][0]==r.max()
        assert b['lo'][0]==(B&(cases==0)).all(axis=0).sum()
        assert b['hi'][0]==(B&(cases==0)).any(axis=0).sum()
        np.testing.assert_array_equal(t['S'][0],(x[0]>=0)&(B.min(axis=0)==B.max(axis=0)))


def panel():
    names=['IRAO']+[str(i) for i in range(16)]
    days=pd.bdate_range('2014-10-01','2015-03-31')
    return pd.concat([pd.DataFrame(dict(date=days,ticker=i,rv=1.+np.arange(len(days))%3))
                      for i in names],ignore_index=True),names,days.to_numpy('datetime64[D]')


def test_future():
    df,names,d=panel()
    days=d[-20:]
    x=s.at(df,names,days)
    for j in (0,-1):
        clipped=df[df.date<days[j]].copy()
        changed=df.copy()
        changed.loc[changed.date>=days[j],'rv']=0
        for f in (changed,clipped):
            np.testing.assert_array_equal(s.at(f,names,days[[j]]),x[[j]])
    assert (s.at(df,names,np.array(['2015-01-21'],dtype='datetime64[D]'))[0,0]==-1)


def test_lag_and_quarter():
    df,names,d=panel()
    df=df[~((df.ticker=='0')&(df.date==d[-2]))]
    for h in (1,5,22):
        obs=s.mature(df,names,d[-40:],h)
        assert not obs[-h:].any()
        assert obs[-h-1,2] and not obs[-h-1,1]
    obs=s.mature(df,names,d,1)
    assert not obs[d==np.datetime64('2015-01-19'),0].item()


def test_unknown():
    x=np.full((2,17),-1)
    t,b=g.votes(x)
    assert (b['joint_hi']==9).all() and (b['hi']==17).all()
    assert t['U'].all() and not t['S'].any()
    assert g.chance(0,16)[0]==g.F(9,17)
    with pytest.raises(ValueError):
        g.votes(2*x)
