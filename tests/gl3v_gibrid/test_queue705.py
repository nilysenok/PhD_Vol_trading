import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue705 as proj, screen705 as run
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



def test_mass():
    y=np.array([0.,1.,4.,12.,1.e5])
    x=proj.pieces(y,np.ones(5),np.ones(5))
    np.testing.assert_array_equal(x.sum(1)[[0,2,3]],y[[0,2,3]])
    np.testing.assert_array_max_ulp(x.sum(1)[1:2],y[1:2],maxulp=1)
    np.testing.assert_allclose(x.sum(1),y,atol=1.e-11,rtol=1.e-11)
    np.testing.assert_array_equal(x[2],[1,2,1])
    assert x[-1,1]==pytest.approx(8.,rel=.0001)
    assert x[:,0].argmax()==2 and np.all(np.diff(x[:,1])>0.)
    assert x[-1,2]>99990.


def test_empty():
    vals=list(proj.cells(np.arange(2),np.ones((2,3)),np.full(2,3.),
                         np.ones((2,8),dtype='u1'),np.array([2.,3.,4.]),9.))
    assert len(vals)==23
    for f,k,n,nv,mu in vals:
        assert n==nv
        if not n:
            np.testing.assert_array_equal(mu,[2,3,4])
    assert len([z for z in vals if z[2]==0])==14


def test_onset():
    v=np.tile(np.arange(32).astype('datetime64[D]')[:,None],(1,17))
    y=np.full(v.shape,4.)
    y[:,1]=0.
    c=np.ones((*v.shape,8),dtype='u1')
    def calculate(end):
        one=np.ones_like(y[:end])
        return proj.train(v[:end],y[:end],one,c[:end],one,c,{},list(range(17)),run.outputs(),False)
    assert not calculate(21)
    a=calculate(22)
    y[:,3]=0.
    b=calculate(22)
    for k in a[3]:
        ix=0 if k!='0' else None
        if ix is not None:
            np.testing.assert_array_equal(a[3][k][ix],b[3][k][ix])
    price=proj.predict(a,c,np.ones_like(y))
    assert all((u>0).all() for u in price.values())
    assert len(set(float(u[0,3]) for u in price.values()))>1


def test_grid():
    rng=np.random.default_rng(42)
    fit={0:{k:rng.uniform(size=(n,3)) for k,n in zip('0ZCPMBLDJ',[1]+[2]*7+[8])}}
    c=rng.integers(0,2,size=(40,1,8))
    xp=np.full((40,1),2.)
    for word,y in proj.predict(fit,c,xp).items():
        for row,val in zip(c[:,0],y[:,0]):
            flags=dict(zip('vZCPMBLD',row))
            flags.update({'0':0,'J':int(''.join(map(str,row[2:5])),2)})
            a=sum(fit[0][letter][flags[letter],j] for j,letter in enumerate(word))
            assert val==(2.*a if row[0] else 2.)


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
    assert len(result['ledger'])==27*3*len(run.blocks(yr))
    assert len(run.decision(result))==9
    assert len(result['mass'])==153
    assert len(result['cells'])==result['support'].ready.sum()*23
    t=np.datetime64(str(yr)+'-02-01')
    state=run.queue703.data(panel,names)
    def single(a):
        return run.queue703.query(a,names,names[0],np.array([t]),np.ones((1,3)))
    for alt in (panel[panel.date<t],panel.assign(rv=np.where(panel.date<t,panel.rv,0.))):
        for a,b in zip(single(state),single(run.queue703.data(alt,names))):
            np.testing.assert_array_equal(a,b)
