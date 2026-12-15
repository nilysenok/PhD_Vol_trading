import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue702 as proj, screen702 as run
from models_v2.gl3v.gibrid.queue687 import features,calendar
def fixture(yr=2016):
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.bdate_range('2014-06-02',str(yr)+'-12-31')
    rng = np.random.default_rng(619)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.35*rng.normal(size=len(d)*17))))
    x['jump'] = rng.random(len(x))*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.isin(d[[168,173]]))]
    x.loc[(x.ticker=='T03')&x.date.eq(d[172]),['rv','jump']] = 0.
    return names,x,d.to_numpy('datetime64[D]')


def test_null():
    a=np.linspace(.5,2.,17)
    G=a[:,None]*a*(1-np.eye(17))
    E=(1-np.eye(17))/16.
    np.testing.assert_allclose(proj.normalize(G),E,atol=1.e-12)
    with pytest.raises(ValueError,match='zero e'):
        proj.solve(np.zeros(17),np.eye(17),E)
    u=proj.solve(a,np.eye(17),E)[0]
    with pytest.raises(ValueError,match='indistinguishable'):
        proj.support(np.ones((8,17)),u[0])


def test_derivative():
    rng=np.random.default_rng(42)
    x=rng.random((17,17))
    G=proj.normalize((x+x.T)*(1-np.eye(17)))
    z=rng.uniform(-1,1,size=(24,17))
    r=rng.lognormal(size=z.shape)
    maps,norms,_=proj.solve(rng.normal(size=17),np.eye(17),G)
    assert np.isfinite(norms).all()
    for u in maps:
        w,h,s=proj.measure(z,r,u)
        b=proj.design(z,u)
        def f(t):
            return (-r[:,None,:]*np.expm1(-t*b)-t*b).mean((0,2))
        step=1.e-4
        np.testing.assert_allclose((f(step)-f(-step))/(2.*step),w,atol=1.e-10)
        np.testing.assert_allclose(-(f(step)+f(-step))/step**2,h,atol=1.e-10)
        d=((r[:,None,:]-1.)*b).mean(2)
        a=d[:,0]-d[:,1:].mean(1)
        assert s['minimum']==pytest.approx(min(np.delete(a,j).mean() for j in range(len(d))))


def test_calendar():
    names,panel,d=fixture()
    days=np.unique(panel.loc[(panel.date>='2015-01-01')&(panel.date<'2015-05-01'),'date'].to_numpy('datetime64[D]'))
    end=np.datetime64('2015-05-01')
    v,r=calendar(panel,names,days,end,True)
    p=panel[panel.date<pd.Timestamp(end)]
    x,y=calendar(p,names,days,end,True)
    np.testing.assert_array_equal(x,v)
    np.testing.assert_array_equal(y,r)
    assert not (v[:,0]==np.datetime64('2015-01-20')).any()
    assert np.isnat(v).any() and np.nanmax(v[~np.isnat(v)])<end


@pytest.mark.parametrize('yr',[2016,2018])
def test_flow(monkeypatch,yr):
    names,panel,d=fixture(yr)
    panel=panel[~panel.date.isin(d[[168,173]])].copy()
    d=np.unique(panel.date.to_numpy('datetime64[D]'))
    rng=np.random.default_rng(81)
    data={}
    for b in run.blocks(yr):
        days=(d>=np.datetime64(b.start_time,'D'))&(d<=np.datetime64(b.end_time,'D'))
        for h in run.prev.H:
            data['full',h,str(b)]={k:np.exp(.2*rng.normal(size=(sum(days),17))) for k in ('T','XP')}
    u=rng.normal(size=(17,17))
    G=proj.normalize(np.exp(u+u.T)*(1.-np.eye(17)))
    monkeypatch.setattr(proj,'graph',lambda *args:G)
    monkeypatch.setattr(proj,'check',lambda *args:None)
    def execute(release,p):
        out=run.outputs()
        run.branch('full',yr,p,data,out,release)
        return out
    a=execute(True,panel)
    assert len(a['decision'])==9
    assert len(a['score'])==(yr-2015)*4*153
    panel.loc[panel.date.dt.year>=yr,'rv']=88.
    data['full',1,str(yr)]['XP'][:]=5.
    test=execute(False,panel)
    assert a['directions']==test['directions'] and not test['score']
    y=execute(True,panel)
    n=(yr-2015)*4*153-153
    assert a['score'][:n]==y['score'][:n]
