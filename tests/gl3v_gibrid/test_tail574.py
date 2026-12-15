import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import tail574 as t


def test_balance():
    x = np.arange(53)%2
    z = np.arange(53.)**2
    m,mu = t.contrast(z,x)
    assert mu[x].mean()==pytest.approx(m)
    np.testing.assert_allclose(mu[1]-mu[0],
        (z[x==1].mean()-z[x==0].mean())/(1+22/26+22/27))


def test_fixed_moving():
    y = np.arange(100.)
    x = np.arange(100)%2
    b = np.full(100,89.)
    high = t.table(y,x,b,b,True)
    move = t.table(y,x,b,b,False)
    for k in (*t.K,0):
        assert high[k][0]==89.
        assert sum(high[k][3:5])==10
        np.testing.assert_array_equal(high[k][1:],move[k][1:])
        assert np.all(high[k][14:16]>0)
        np.testing.assert_allclose(high[k][14:16], t.table(y*2,x,b*2,b*2,True)[k][14:16])


def test_one_tail():
    y = np.r_[np.zeros(99),2.]
    x = np.arange(100)%2
    a = t.table(y,x,np.ones(100),np.ones(100),True)
    assert a[22][0]==1. and a[22][-1]==0.
    assert a[5][-1]>0 and a[63][-1]>0
    for v in a.values():
        np.testing.assert_allclose(v[14:16].mean(),.02)


def test_constant():
    y = np.arange(50.)
    f = y+1.
    for p in t.table(y,np.zeros(50,int),f,f,True).values():
        assert p[-1]==0.
        assert p[14]==pytest.approx((y/f).mean())
    for p in t.table(y*0,np.zeros(50,int),f,f,True).values():
        assert p[14]==p[15]==1.


def test_distinct_changes():
    y = np.r_[np.ones(45),np.full(5,2.),np.ones(45),np.full(5,4.)]
    x = np.repeat([0,1],50)
    b = np.ones(100)
    a = t.table(y,x,b,b,True)
    assert a[5][-1]==a[63][-1]==0. and a[22][-1]>0
    y[:45] = .5
    a = t.table(y,x,b,b,True)
    assert a[5][-1]==0. and a[63][-1]>0


def test_censor():
    g = pd.DataFrame(dict(h=22,ticker='x',date=pd.date_range('2015-01-01',periods=122),
                          B=1.,y=np.arange(122.),wide=np.arange(122)%2,drop_train=False))
    g['tp'] = g.date+pd.Timedelta(days=22)
    def before(frame):
        mature = t.runner.mem.mature((None,frame),g.date.iloc[100])
        return t.profile(mature,5,None,None,1.)
    a = before(g)
    g.loc[78:,'y'] = 1.e8
    for key in a:
        np.testing.assert_array_equal(a[key][1],before(g)[key][1])
        np.testing.assert_array_equal(a[key][1],before(g.iloc[:78])[key][1])
    g['month_ready'] = 1.
    g.loc[0,'y'] = 0.
    s = t.score(g,{(22,'x'):(None,None,(78,(1.,0.,{},a)))},22)
    assert all(v['n']==122 for v in s)
    assert all(v['brier']==v['brier_t'] for v in s[1:])
