"""K575. Only generated prices, exposures and labels."""
from itertools import combinations
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pause572 as p


def test_tail():
    for m in range(2,11):
        for n in range(2,m+1):
            c = np.array([m-x[-1] for x in combinations(range(1,m+1),n)])
            for j in range(m-n+1):
                assert p.long_pause(m,n,j)==int(2*(c>=j).sum()<=len(c))
    assert p.long_pause(4,2,1)==1 and p.long_pause(4,4,0)==0
    with pytest.raises(ValueError):
        p.long_pause(4,1,1)


def test_lag():
    # K574 lag already applied; both dates must belong to this ticker.
    d = pd.DataFrame(dict(date=np.tile(pd.date_range('2015-01-01',periods=8),2),
                          ticker=np.repeat(['A','B'],8),slots=4,exits=2,censor=[0,1,1,0,1,0,1,0]*2,
                          cross5_ready=[0,1,1,1,1,0,1,1]*2))
    z = p.states(d)
    assert z.tolist()==[-1,-1,3,1,2,-1,-1,1]*2
    pd.testing.assert_series_equal(z.iloc[:10],p.states(d.iloc[:10]))
    d.loc[10:,'censor'] = 1
    pd.testing.assert_series_equal(z.iloc[:10],p.states(d).iloc[:10])
    with pytest.raises(ValueError):
        p.states(d.assign(slots=4.5))


def test_labels():
    d = pd.DataFrame(dict(y=[0.,1.,2.,2.,2.],jump=[0.,1.,1.,1.1,2.],
                          B=1.,drop_train=[False]*4+[True]))
    np.testing.assert_array_equal(p.labels(d),[2,2,1,0,-1])
    with pytest.raises(ValueError):
        p.labels(d.assign(jump=4.))


def test_refinement():
    count = np.array([[2,1,12],[11,1,3],[2,4,5],[0,0,14]])
    amount = count*np.array([3.,2.,.5])
    x = p.formulas((count,amount),(count*0,amount*0.))
    for k,tab in x.items():
        np.testing.assert_allclose(tab[:,:3].sum(1),1.)
        np.testing.assert_array_equal(tab[:,3:6],x[5][:,3:6])
        np.testing.assert_array_equal(tab[:,7:],x[5][:,7:])
        if k!=5:
            assert not np.array_equal(tab[:,6],x[5][:,6])
        np.testing.assert_array_equal(tab[::2,3:6],tab[1::2,3:6])
        assert (tab[:,6:] > 0.).all()
    np.testing.assert_array_equal(x[63][:,:3],x[63][:,3:6])
    np.testing.assert_array_equal(x[22][:,2],x[22][:,5])
    np.testing.assert_allclose(x[5][:,0]/x[5][:,1],x[5][:,3]/x[5][:,4])
    assert x[22][3,6]==pytest.approx(x[22][3,7])
    # No distinction between A and D if both conditional means are one.
    y = p.formulas((count,count),(count*0,amount*0.))
    for tab in y.values():
        np.testing.assert_allclose(tab[:,6:],1.)
    # A rare event elsewhere moves an otherwise empty high class.
    low = count.copy()
    low[:,:2] = 0
    alone = p.formulas((low,low*.5),(count*0,amount*0.))
    other = p.formulas((low,low*.5),(count,amount))
    assert (alone[5][:,0]<other[5][:,0]).all()


def test_training_prefix():
    g = pd.DataFrame(dict(date=np.tile(pd.date_range('2015-01-01',periods=80),2),
                          ticker=np.repeat(['A','B'],80),state=np.tile(np.arange(4),40),
                          y=np.tile([0.,2.,1.,.1,4.],32),h=22,B=1.,drop_train=False))
    g['tp'] = g.date+pd.Timedelta(days=22)
    g['jump'] = g.y*np.tile([.1,.7],80)
    def fitted(a):
        s = a.assign(route=p.labels(a))
        past = p.runner.mem.mature((None,s,None),cut)
        return p.panel(past.groupby('ticker'),22)
    cut = g.tp.iloc[51]
    first = fitted(g)
    g.loc[g.tp>=cut,'y'] = 1.e7
    for new in (fitted(g),fitted(g[g.tp<cut])):
        for t in first:
            assert first[t][:2]==new[t][:2]
            for k in first[t][-1]:
                np.testing.assert_array_equal(new[t][-1][k],first[t][-1][k])
    cut = g.tp.iloc[20]
    assert fitted(g)['A'][-1] is None
