import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue715 as proj, screen715 as run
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




def test_time():
    r=np.full((38,17),8)
    r[25,:8]=10
    k=np.array([25,26])
    x=proj.signals(r,k)
    assert not x[0].any()
    assert x[1,16,0].tolist()==[1,1,1,1,0]
    assert x[1,0,0].tolist()==[1,0,0,1,0]
    r[[24,25]]=r[[25,24]]
    assert proj.signals(r,k)[1,16,0].tolist()==[1,1,-1,1,0]
    r[24,:]=8
    for n in (3,4):
        r[24,:n]=10
        assert proj.signals(r,k)[1,16,0,3]==int(n==4)
    r[22,1]=-2
    assert not proj.signals(r,k)[1,16].any()
    r[22,1]=-1
    assert not proj.signals(r,k)[1,16].any()
    assert proj.signals(r,k)[1,1,:,0].all()


def test_independence():
    rng=np.random.default_rng(515)
    r=rng.integers(0,100,(99,17))
    k=np.arange(82)
    before=proj.signals(r,k)
    r[:,3]=0
    np.testing.assert_array_equal(proj.signals(r,k)[:,3],before[:,3])
    r[:,:]=rng.integers(0,100,(99,17))
    before=proj.signals(r,k)
    r[81:]=-1
    for short in (r,r[:81]):
        np.testing.assert_array_equal(before,proj.signals(short,k))


def test_turns():
    a=np.array([[1,1,-1,1,-1],[1,1,1,0,1],[1,1,1,1,0],[1,0,0,0,1]],dtype='i1')
    for s in (np.array([3.,1.,0.,4.]),np.array([0.,0.,0.,1.]),np.ones(4)):
        model,params=proj.cell(a,s)
        f=proj.predict({0:model},a[:,None],np.ones((4,1)))[:,0]
        np.testing.assert_allclose(f[:3].mean(0)[1:4],f[0,0])
        assert f[:3,4].mean()==pytest.approx(1.)
        assert np.all(f>0.)
        assert f[3,1]==f[3,0]
        assert params['t_weight']==1/23
    for data in (a[1:],a[-1:]):
        model,params=proj.cell(data,np.ones(len(data)))
        assert (model[2]==1).all()
    with pytest.raises(ValueError):
        proj.cell(a,np.zeros(4))


def test_cut():
    names,p,d=fixture()
    s=d[191:268]
    cut=d[263]
    s=s[s<cut]
    v,y=calendar(p,names,s,cut,True)
    assert v[-23,0,2]==d[262] and np.isnat(v[-22,0,2])
    assert np.isnat(v[-1]).all()
    assert np.any(v[:,0,2].astype('datetime64[M]')>s.astype('datetime64[M]'))
    for part in [p[p.date<cut],p.assign(rv=np.where(p.date<cut,p.rv,15.))]:
        for a,b in zip(calendar(part,names,s,cut,True),(v,y)):
            np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize('yr',[2016,2018])
def test_flow(yr):
    names,panel,d=fixture(yr)
    rng=np.random.default_rng(23)
    tag='full' if yr==2016 else 'T2019'
    data={}
    for b in run.blocks(yr):
        days=(d>=np.datetime64(b.start_time,'D'))&(d<=np.datetime64(b.end_time,'D'))
        for h in run.prev.H:
            data[tag,h,str(b)]={r:np.exp(.2*rng.normal(size=(sum(days),17))) for r in proj.PARENTS}
    out=run.outputs()
    run.branch(tag,yr,panel,data,out,io.BytesIO(),True)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    assert len(result['ledger'])==23*3*len(run.blocks(yr))
    assert len(run.decision(result))==9
    assert len(result['support'])==len(run.blocks(yr))*153
    assert (result['ledger'].query('block=="2015Q1" and rule=="SR"').sha256.to_list()
            ==result['ledger'].query('block=="2015Q1" and rule=="XP"').sha256.to_list())
    t=np.datetime64(str(yr)+'-02-01')
    history=d[(d>=np.datetime64('2015-01-01'))&(d<np.datetime64(str(yr)+'-01-01'))]
    start=np.datetime64(str(yr)+'-01-01')
    full=run.setup(panel,names,history,start)
    for alt in (panel[panel.date<t],panel.assign(rv=np.where(panel.date<start,panel.rv,0.))):
        for obs,ref in zip(run.setup(alt,names,history,start),full):
            np.testing.assert_array_equal(obs,ref)
