import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue697 as proj, screen697 as run
from models_v2.gl3v.gibrid.queue687 import features,calendar
def fixture(yr=2016):
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.bdate_range('2014-06-02',str(yr)+'-12-31')
    rng = np.random.default_rng(619)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.35*rng.normal(size=len(d)*17))))
    x['jump'] = rng.random(len(x))*x.rv
    x.loc[(x.ticker=='T03')&x.date.eq(d[172]),['rv','jump']] = 0.
    return names,x,d.to_numpy('datetime64[D]')







def sample():
    rng=np.random.default_rng(77)
    r=rng.uniform(.25,2.,size=(11,17))
    z=rng.uniform(-1.,1.,size=r.shape)
    z-=z.mean(1,keepdims=True)
    return r,z


def test_derivative():
    r,z=sample()
    grad=proj.cohort(r,z)[0]
    def f(b):
        err=r-b
        fit=np.exp(b)
        for i in range(60):
            fit*=r.sum(0)/fit.sum(0)
            fit*=r.sum(1,keepdims=True)/fit.sum(1,keepdims=True)
        a=fit-r*np.log(fit)
        v=err-err.mean(0)-err.mean(1,keepdims=True)+err.mean()
        return np.array([.5*((err-1.)**2).sum(),.5*((err-err.mean(0))**2).sum(),
                         .5*(v*v).sum(),a.sum()])/len(r)
    for i in range(17):
        step=1.e-4
        b=z*np.eye(17)[i]*step
        np.testing.assert_allclose((f(-b)-f(b))/(2*step),grad[i],atol=2.e-9,rtol=0.)


def test_load():
    r,z=sample()
    a=proj.cohort(r,z)[0]
    b=proj.cohort(r+np.arange(17),z)[0]
    np.testing.assert_allclose(a[:,1:3],b[:,1:3],atol=1.e-12)
    assert abs(a[-1,3]-b[-1,3])>1.e-7
    r[0]=0.
    r[:,1]=0.
    assert np.isfinite(proj.cohort(r,z)[0]).all()
    np.testing.assert_array_equal(proj.cohort(r*0.,z)[0][:,1:],0.)


def test_intervals():
    x=np.ones((4,18,4))
    x[:,0,2:]=-1
    x[1,2,1]=0
    fields,stats=proj.intervals(x)
    assert stats['Vrev']==1 and stats['Vnew']==1 and stats['Slost']==1
    y=np.concatenate([x,-x])
    a,b=proj.intervals(y)
    assert all(b[k]==0 for k in 'DSVA')
    assert all((a[k+'sign']==0).all() for k in 'DSVA')
    x[1,-1,1]=0
    with pytest.raises(ArithmeticError):
        proj.intervals(x)


def test_dates():
    names,p,d=fixture()
    old=run.year_slice(p,2015,True)
    p.loc[p.date.dt.year==2016,'rv']=88.
    for q in (p,p[p.date.dt.year<2016]):
        alt=run.year_slice(q,2015,True)
        for x,y in zip(old[2:],alt[2:]):
            np.testing.assert_array_equal(x,y)
    s=d[d.astype('datetime64[Y]')==np.datetime64('2015')][old[2]]
    v=old[3]
    assert len(proj.quarters(s,v))==len(s)
    assert (v<np.datetime64('2016-01-01')).all()
    v[3,3,0]+=1
    with pytest.raises(ValueError):
        proj.quarters(s,v)


def test_all(monkeypatch):
    _,p,d=fixture(2018)
    def mock(tag):
        end=run.cache621.ENDS[tag]
        data={}
        for b in run.blocks(end):
            m=(d>=np.datetime64(b.start_time,'D'))&(d<=np.datetime64(b.end_time,'D'))
            rng=np.random.default_rng(b.start_time.year*5+b.start_time.month)
            for h in proj.H:
                data[tag,h,str(b)]={k:np.exp(.2*rng.normal(size=(m.sum(),17))) for k in ('T','XP')}
        return data,None
    monkeypatch.setattr(run.cache621,'load',mock)
    monkeypatch.setattr(run,'source',lambda end:p[p.date<=end].copy())
    pre=run.build(False,False)
    out=run.build(True,False)
    pd.testing.assert_frame_equal(pre['coverage'],out['coverage'])
    assert len(out['summary'])==36
