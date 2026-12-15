import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue717 as proj, screen717 as run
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



def test_empty():
    v=np.full((30,17),np.datetime64('NaT','D'))
    x=np.full(v.shape,2,dtype='u1')
    for ch in 'SVA':
        active,pred=proj.forecast(ch,v,x,x,x)
        assert not active and np.all(pred.sum(-1)==1)
        if ch=='A':
            assert np.all(pred[:,:,:,1:3]==0)
        else:
            assert np.all(pred==.25)


def test_pooled():
    v=np.tile(np.arange(30).astype('datetime64[D]')[:,None],(1,17))
    x=(np.arange(v.size).reshape(v.shape)%2).astype('u1')
    z=np.where(x,2,4)
    x[:,1]=0
    z[:,2]=3
    assert not proj.forecast('S',v,x,z,x)[0]
    z[:,2]=4
    ask=np.tile(np.arange(3)[:,None],(1,17))
    ready,table=proj.forecast('V',v,x,z,ask)
    assert ready
    np.testing.assert_array_equal(table[2,:,1],table[2,:,0])
    np.testing.assert_array_equal(table[1,1,1],table[1,1,0])
    assert table[0,0,0,1]==(15+22*240/510)/52
    assert table[1,0,1,1]==(15+22*table[0,0,0,1])/37
    with pytest.raises(ValueError):
        proj.forecast('A',v,x,z,ask)
    ready,f=proj.forecast('A',v,x,np.where(z==2,1,8),ask)
    assert ready and not proj.bounds(f[0],np.full(17,9))[:,12:14].any()


def test_brute():
    f=np.array([[[.25]*4,[.1,.2,.6,.1],[.5,.1,.3,.1]]]*15)
    ranges=proj.bounds(f,np.arange(1,16))
    for j in range(1,16):
        ix=[i for i in range(4) if j&(1<<i)]
        scores=((f[0,:,None]-np.eye(4)[ix])**2).sum(-1)
        for k,(a,b) in enumerate([(0,1),(0,2),(2,1)]):
            gain=scores[a]-scores[b]
            np.testing.assert_allclose(ranges[j-1,6+2*k:8+2*k],[min(gain),max(gain)],atol=1.e-15)
    assert ranges[2,12]+ranges[2,14]<ranges[2,6]-.1
    for i in (0,1,3,7):
        assert abs(ranges[i,12]+ranges[i,14]-ranges[i,6])<1.e-15
    with pytest.raises(ValueError):
        proj.bounds(f,np.zeros(15,dtype=int))


def test_cut():
    names,p,d=fixture()
    cut,t=d[261],d[270]
    hist=d[160:261]
    a=proj.stripped(p,names,hist,cut,t)
    for sub in [p[p.date<t],p.assign(rv=np.where(p.date<t,p.rv,4.0)),p[p.date<=t]]:
        b=proj.stripped(sub,names,hist,cut,t)
        for jk in b:
            assert a[jk][0]==b[jk][0]
            np.testing.assert_array_equal(a[jk][1],b[jk][1])
    v,_,_=proj.prefix(p,names,hist,cut)
    assert (v[~np.isnat(v)]<cut).all() and np.isnat(v[-1]).all()
    assert v[-23,0,2]==d[260]
    assert not np.any(v[:,0]==np.datetime64('2015-01-20'))
    assert np.isnat(v[8,2]).all()


@pytest.mark.parametrize('yr',[2016,2018])
def test_flow(yr):
    names,panel,d=fixture(yr)
    tag='full' if yr==2016 else 'T2019'
    a,b,c=run.branch(tag,yr,panel)
    assert len(b)==17*len(a)==153*len(run.blocks(yr))
    assert len(c)==sum(r['dates'] for r in a)
    assert all(r['win']==0 and r['qp_lo']==0 for r in a if r['block']=='2015Q1')
    assert all(r['requests']==r['pairs']+r['absent'] and r['qp_lo']<=r['qp_hi'] for r in a)
    assert all(r['dir_lo']==r['dir_hi']==0 for r in a if r['channel']=='A')
    panel.loc[panel.ticker.eq('T08')&panel.date.isin(d[191::9]),'rv']=50.
    a,b,c=run.branch(tag,yr,panel)
    assert all(r['active'] for r in a if r['block']==str(yr))
