import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue713 as proj, screen713 as run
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




def test_exact():
    x=np.array([0,0,1,1])
    z=np.array([0,1,0,1])
    r=np.array([0.,4.,3.,1.e5])
    a,rows=proj.cell(x,z,r)
    assert a[0,2]==a[1,2]==1.
    assert a[0,3]<1.<a[1,3]
    assert rows[0]['c0']==1.5 and rows[0]['u1']==49998
    for v in rows:
        np.testing.assert_allclose(v['remainder'],v['d'])
    same,_=proj.cell(z,z,r)
    np.testing.assert_allclose(same[:,2],same[:,3])
    np.testing.assert_allclose(same[:,4],same[:,5])
    assert np.all(a[2]==1.)


def test_empty():
    x=np.array([1,1,1])
    z=np.array([0,0,0])
    table,rows=proj.cell(x,z,np.array([0.,1.,2.]))
    assert np.all(table==1.) and rows[0]['nx']==0
    with pytest.raises(ValueError):
        proj.cell(x,z,np.zeros(3))
    with pytest.raises(ValueError):
        proj.cell(x,z,np.array([1.,np.nan,2.]))


def test_response():
    rng=np.random.default_rng(42)
    for n in (1,5,50,100):
        x,z=rng.integers(0,2,size=(2,n))
        r=rng.exponential(3.,size=n)
        table,rows=proj.cell(x,z,r)
        for t in rows:
            i=t['state']
            u=t['q']+t['weight']*(t['qx']-t['q'])
            m=t['m']
            base=(1-u)*(t['c0']+t['u0'])+u*(t['c1']+t['u1'])
            direct=(1-t['weight'])*m+t['weight']*t['mx']
            np.testing.assert_allclose(table[i,4:6],m+t['gamma']*(np.array([base,direct])-m))
    assert np.all(table>0.)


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
    assert (result['ledger'].query('block=="2015Q1" and rule=="SC"').sha256.to_list()
            ==result['ledger'].query('block=="2015Q1" and rule=="XP"').sha256.to_list())
    t=np.datetime64(str(yr)+'-02-01')
    history=d[(d>=np.datetime64('2015-01-01'))&(d<np.datetime64(str(yr)+'-01-01'))]
    start=np.datetime64(str(yr)+'-01-01')
    full=run.setup(panel,names,history,start)
    for alt in (panel[panel.date<t],panel.assign(rv=np.where(panel.date<start,panel.rv,0.))):
        for obs,ref in zip(run.setup(alt,names,history,start),full):
            np.testing.assert_array_equal(obs,ref)
