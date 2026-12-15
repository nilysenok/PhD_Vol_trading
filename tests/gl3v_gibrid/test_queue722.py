import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue722 as proj, screen722 as run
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




def test_axes():
    axes=np.stack(list(proj.DIRECTIONS.values()))
    v=axes@axes.T
    np.testing.assert_allclose(v,np.diag(np.diag(v)),atol=1.e-14)
    r=1+np.array([1,5,22])*.1
    d=.2*axes[2]
    assert abs((r*d).sum())<1.e-14 and np.log1p(d).sum()<0


def test_solution():
    rng=np.random.default_rng(42)
    d=rng.uniform(-1,1,size=(30,17,3))
    r=rng.exponential(size=d.shape)
    ok=rng.random(d.shape[:2])>.25
    ok[:,0]=False
    theta,grad,info,w,est=proj.optimize(d,r,ok)
    assert theta[1]==info[0]==0 and est[0]==theta[0]
    def objective(t):
        v=np.where(ok[:,:,None],r*d*t-np.log1p(d*t),0.)
        return (v.mean(2).sum(1)/ok.sum(1)).sum()+11*t*t
    for t in (0.,theta[0],.49):
        delta=1.e-5
        num=(objective(t+delta)-objective(t-delta))/(2*delta)
        exact=22*t+sum(np.mean(d[j,m]*(r[j,m]-1/(1+t*d[j,m]))) for j,m in enumerate(ok))
        np.testing.assert_allclose(num,exact,atol=1.e-8)
    np.testing.assert_allclose(grad,0,atol=1.e-12)
    assert np.all((est>=-.5)&(est<=.5))


def test_boundary():
    d=np.ones((45,17,3))
    for scale,expect in [(0.,.5),(1.,0.),(1000.,-.5)]:
        sol=proj.optimize(d,d*scale,d[:,:,0]>0)[0]
        np.testing.assert_array_equal(sol,np.full(18,expect))
    assert not proj.optimize(d,d,d[:,:,0]<0)[0].any()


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
    panel.loc[panel.ticker.eq('T08')&panel.date.isin(d[191::9]),'rv']=50.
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
    assert len(result['support'])==len(run.blocks(yr))*51
    assert (result['ledger'].query('block=="2015Q1" and rule=="AT"').sha256.to_list()
            ==result['ledger'].query('block=="2015Q1" and rule=="XP"').sha256.to_list())
    assert result['support'].p1.sum()>0
    assert len(result['params'])>0
    t=np.datetime64(str(yr)+'-02-01')
    history=d[(d>=np.datetime64('2015-01-01'))&(d<np.datetime64(str(yr)+'-01-01'))]
    start=np.datetime64(str(yr)+'-01-01')
    full=run.setup(panel,names,history,start,True)
    for alt in (panel[panel.date<t],panel.assign(rv=np.where(panel.date<start,panel.rv,0.))):
        for obs,ref in zip(run.setup(alt,names,history,start,True),full):
            np.testing.assert_array_equal(obs,ref)
