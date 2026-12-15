import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue696 as proj, screen696 as run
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






def sample(yr,shock,aligned=True):
    v=np.arange(str(yr)+'-01-01',str(yr)+'-01-11',dtype='datetime64[D]')[:,None]
    v=v+(np.zeros(17,dtype=int) if aligned else 12*np.arange(17))
    z=np.broadcast_to(np.linspace(-1.,1.,len(v))[:,None],v.shape)
    r=2.+.1*z
    if shock:
        r[0]+=10.
    return r,z,z>0,v


@pytest.mark.parametrize('joint',[True,False])
def test_simultaneous(joint):
    a=proj.cohort(*sample(2015,False,joint))
    b=proj.cohort(*sample(2016,True,joint))
    d,s=proj.change(a,b)
    assert s['A']==(17 if joint else 1)
    assert s['date']=='2016-01-01'
    assert s['robust']==0 and s['flip_l']==17 and s['passA']==int(joint)
    with pytest.raises(ValueError):
        proj.change(b,b)


def test_zero():
    r,z,c,v=sample(2015,False)
    r[:,0]=0
    r[:-1,1]=0
    r[:,2]=2.
    a=proj.cohort(r,z,c,v)
    assert np.isnan(a[0]['l'][0]) and a[0]['undefined'][1]==1
    assert proj.sign(a[0]['l'][2])==0
    b=proj.cohort(*sample(2016,False))
    d,s=proj.change(a,b)
    assert s['missing']==1
    v[1,2]=v[0,2]
    with pytest.raises(ValueError):
        proj.cohort(r,z,c,v)


def test_scale():
    r,z,c,v=sample(2015,True)
    p=proj.cohort(r,z,c,v)
    a=p[0]
    def f(b):
        return np.log((r*np.exp(-b*z)).mean(0))+b*z.mean(0)
    np.testing.assert_allclose((f(-1.e-5)-f(1.e-5))/2.e-5,a['l'],atol=1.e-10)
    r2,z2,c2,v2=sample(2016,True)
    b=proj.cohort(r2*4,z2,c2&False,v2)
    np.testing.assert_allclose(a['l'],b[0]['l'])
    d,s=proj.change(p,b)
    assert s['partial']==17 and s['N']>0.
    assert abs(d['reaction']).max()<1.e-12


def test_cut():
    names,p,d=fixture()
    old=run.year_slice(p,2015,True)
    assert old[1]['split']>0 and old[1]['vmax']<'2016-01-01'
    p.loc[p.date.dt.year==2016,'rv']=88.
    for q in (p,p[p.date.dt.year<2016]):
        alt=run.year_slice(q,2015,True)
        assert old[:2]==alt[:2]
        for x,y in zip(old[2:],alt[2:]):
            np.testing.assert_array_equal(x,y)
    with pytest.raises(ValueError):
        run.year_slice(p[p.date<'2015-02-01'],2015,True)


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
    pre=run.build(False)
    out=run.build(True)
    pd.testing.assert_frame_equal(pre['coverage'],out['coverage'])
    assert len(out['summary'])==12
