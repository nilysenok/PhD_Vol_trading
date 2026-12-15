import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue700 as proj, screen700 as run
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


def test_moments():
    r,z=sample()
    c=z>0.
    a,b=proj.centers(0,np.zeros(17),np.zeros(17))
    assert np.all(a==1.) and np.all(b==.5)
    a=a+np.arange(17)*.02
    out,stats,ok=proj.cohort(r,c,a,b)
    d=c-b
    def gain(x):
        return (x*d*r+np.log1p(-x*d*a)).mean(0)
    step=1.e-5
    np.testing.assert_allclose((gain(step)-gain(-step))/(2*step),out['W'][:-1],atol=1.e-10)
    np.testing.assert_allclose(-(gain(step)+gain(-step))/step**2,out['H'][:-1],atol=1.e-9)
    w=(r-a)*d
    allw=np.column_stack([w,w.mean(1)])
    sub=np.stack([np.delete(allw,i,axis=0).mean(0) for i in range(len(r))])
    np.testing.assert_allclose(sub.min(0),out['lo'],atol=1.e-12)
    np.testing.assert_allclose(sub.max(0),out['hi'],atol=1.e-12)
    d=c.astype(float)-c
    np.testing.assert_array_equal(gain(.1),np.zeros(17))


def test_opposite():
    r=np.ones((4,17))
    r[0]=1.01
    c=r>1.
    v,s,o=proj.cohort(r,c,np.full(17,.5),np.full(17,.9))
    assert s['opposite']==17 and v['J'][-1]>0 and v['W'][-1]<0
    v,s,o=proj.cohort(r,c&False,np.ones(17),np.full(17,.5))
    assert not v['J'].any()


def test_origins():
    x=np.ones((8,17,3))
    t=x.copy()
    t[0,0,1:]=1.2
    sig=proj.events(x,t)
    assert sig['A'].sum()==1 and sig['A'][0,0,0]
    assert sig['V'].sum()==sig['S'].sum()==2
    t[1:]=12.
    t[0,0,0]=1.1
    assert proj.events(x,t)['A'][0,0,0]
    assert np.all(proj.events(x,t)['S'][1:])
    assert not proj.events(x,t)['V'][1:].any()
    for k in 'SVA':
        np.testing.assert_array_equal(proj.events(x,t)[k][:2],proj.events(x[:2],t[:2])[k])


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
    assert len(out['annual'])==54
    p.loc[p.date.dt.year==2018,'rv']=99.
    changed=run.build(True,False)
    cols=['branch','quarter','ticker','h','channel','n','a','b']
    pd.testing.assert_frame_equal(changed['profile'][cols],out['profile'][cols])
    for key in out:
        col='quarter' if key!='annual' else 'year'
        mask=~out[key][col].astype(str).str.startswith('2018')
        pd.testing.assert_frame_equal(changed[key][mask],out[key][mask])
