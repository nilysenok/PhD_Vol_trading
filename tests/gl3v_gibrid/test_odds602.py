import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pair591 as p, odds602 as f, option597 as o


def fixture():
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.date_range('2014-11-01',periods=115)
    rng = np.random.default_rng(591)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.1*rng.normal(size=17*len(d))),jump=0.))
    x.jump = .2*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.eq(d[45]))]
    return x,names,d.to_numpy('datetime64[D]')


def test_history():
    panel,names,d = fixture()
    result = f.inputs(panel,names,d[70:80])
    changed = panel.copy()
    changed.loc[changed.date>=pd.Timestamp(d[79]),['rv','jump']] = 1.e-20
    for q in (changed,panel[panel.date<pd.Timestamp(d[79])]):
        for a,b in zip(result,f.inputs(q,names,d[70:80])):
            np.testing.assert_array_equal(a,b)
    x,m = f.inputs(panel,names,d[40:90])
    assert not (m[:,3]&(1<<3)).any()
    assert not (m[6:8,3]&(1<<2)).any()
    assert m[40,0] and not m[41,0]
    b = np.ones(x.shape[:2])
    i,tp,_,_,_ = f.past(panel,names,d[40:90],5,b,b,x)
    assert not ((i==0)&(tp==d[80])).any()
    assert not ((i==2)&(tp==d[45])).any()


@pytest.mark.parametrize('bad',[4,5])
def test_donors(bad):
    panel,names,d = fixture()
    panel.loc[panel.ticker.isin(names[:bad])&panel.date.eq(d[30]),'rv'] = 0.
    x,m = f.inputs(panel,names,d[[32]])
    assert m[0,16]==2**16-2**bad
    assert (x[0,16]>=0).all()==(bad==4)
    assert not m[0,0]
    y = np.ones(22)*1.e6
    assert f.measurement(y,y)==(0,0)
    y[-1] += 1.
    assert f.measurement(y,y*y)==(1,1)
    assert f.measurement(y*1.e-28,y)==(-1,-1)


def archive(n):
    v = np.arange(n).astype('datetime64[D]')
    x = np.arange(n)%2
    return np.zeros(n,int),v,.5+x,np.ones(n),np.stack([x,x*0,x],axis=1)


@pytest.mark.parametrize('n',[21,22])
def test_support(n):
    a = archive(n)
    with pytest.raises(ValueError):
        f.estimate([a],['a'],a[1][-1])
    params,_ = f.estimate([a],['a'],a[1][-1]+1)
    assert params['MB',0][0]==(n>=22)
    assert not params['JB',0][0]
    assert not params['MX',0][5][1]


def test_transport():
    p = np.array([.5,1.e-9,1.-1.e-9])
    z = np.array([.5,.01,.99])
    for psi in (4.,1.,.25):
        prob = f.table(p,z,psi)
        np.testing.assert_allclose((1.-z)*prob[:,0]+z*prob[:,1],p)
        np.testing.assert_allclose(prob[0,1],np.sqrt(psi)/(1.+np.sqrt(psi)))
    params,_ = f.estimate([archive(22)],['a'],np.datetime64('2014-12-31'))
    q = np.array([[.5],[1.],[1.2]])
    b = np.ones_like(q)
    x = np.ones((3,1,2,3),int)
    x[:,:,0] = 0
    z,d = f.issue(x,q,b,params,['a'])
    assert z['MXR'][1]>1. and z['MXE'][1]<1.
    assert d[1]['outside']==1 and d[1]['no_group']==1
    assert len(list(f.transfer(b,z)))==3
    r = list(params['MX',0])
    r[3] = 1.
    params['MX',0] = tuple(r)
    np.testing.assert_array_equal(f.issue(x,q,b,params,['a'])[0]['MXR'],q)
