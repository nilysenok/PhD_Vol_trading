import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue698 as proj, screen698 as run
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





def sample():
    rng=np.random.default_rng(98)
    t=np.arange('2015-01-01','2015-04-04',dtype='datetime64[D]')
    r=rng.lognormal(size=(len(t),17,3))
    v=t[:,None,None]+np.array([1,5,22])+np.zeros_like(r,dtype=int)
    r[2]=0.
    r[7,:5,:]=0.
    return t,v,r



@pytest.mark.parametrize('which',['S','V'])
def test_schur(which):
    t,v,r=sample()
    y=r[:12,:,0]
    z=np.random.default_rng(998).normal(size=y.shape)
    m=y.mean(0)
    f=np.broadcast_to(m,y.shape) if which=='S' else y.mean(1)[:,None]*m/y.mean()
    root=np.sqrt(f.ravel()/17.)
    slots=np.tile(np.eye(17),(len(y),1))
    design=slots*z.ravel()[:,None]
    if which=='V':
        slots=np.hstack([slots,np.repeat(np.eye(len(y)),17,axis=0)])
    a=design*root[:,None]
    b=slots*root[:,None]
    coef=np.linalg.lstsq(b,a,rcond=None)[0]
    d=a-np.einsum('ij,jk->ik',b,coef)
    g,h=proj.pieces(y,z)[which]
    np.testing.assert_allclose(np.einsum('ij,ik->jk',d,d),h,atol=1.e-10)
    np.testing.assert_allclose(g,((y-f)*z).sum(0)/17,atol=1.e-10)
    g2,h2=proj.pieces(y,z+np.arange(17))[which]
    np.testing.assert_allclose(h2,h,atol=1.e-10)
    np.testing.assert_allclose(g2,g,atol=1.e-10)


def test_pairs():
    t,v,r=sample()
    y,z=r[:,:,1],r[:,:,2]
    g,h=proj.pieces(y,z)['A']
    a,b=proj.pieces(y[::-1],z[::-1])['A']
    np.testing.assert_allclose(g,a)
    np.testing.assert_allclose(h,b)
    for k in 'SVA':
        x,y0=proj.pieces(y*0,z)[k]
        assert not x.any() and not y0.any()
        x,y0=proj.pieces(y[:1],z[:1])[k]
        np.testing.assert_allclose(x,0.,atol=1.e-10)
        np.testing.assert_allclose(y0,0.,atol=1.e-10)


def test_train():
    s,v,r=sample()
    w=features(1.+r,np.exp(.1*r))
    names=list(range(17))
    out=run.outputs()
    fits=proj.fit(w,r,s,{},names,out)
    assert len(out['moments'])==7*51
    for k in proj.CHANNELS:
        b=fits[k+'R'][0]
        np.testing.assert_array_equal(b[0,:,0],b[1,:,0])
        np.testing.assert_array_equal(b[:,:,0],fits[k+'E'][0][:,:,0])
        assert not fits[k+'L'][0][:,:,1].any()
        assert not fits[k+'D'][1].any()
    proj.check_distances({},w,fits,out)
    assert len(out['distance'])==24


def test_boundary():
    names,panel,d=fixture()
    s=d[(d>=np.datetime64('2015-01-01'))&(d<np.datetime64('2015-05-01'))]
    cut=np.datetime64('2015-04-01')
    s=s[s<cut]
    v,r=calendar(panel,names,s,cut,True)
    vp,rp=calendar(panel[panel.date<pd.Timestamp(cut)],names,s,cut,True)
    np.testing.assert_array_equal(r,rp)
    assert np.array_equal(v.view('i8'),vp.view('i8'))
    assert np.isnat(v).any() and np.nanmax(v[~np.isnat(v)])<cut
    assert not (v[:,0]==np.datetime64('2015-01-20')).any()
    x=np.ones((2,17,3))
    fits=proj.fit(np.empty((0,17,3,4)),x[:0],s[:0],{},names,run.outputs())
    fits['VR'][0][0,:,:]=500.
    fits['VR'][0][0,:,0]=-500.
    p,cap=proj.forecast(x,x,fits)['VR']
    np.testing.assert_allclose(np.log(p).sum(1),0.,atol=1.e-12)
    assert cap.all() and p.max()==pytest.approx(2.)


def test_branch():
    names,panel,d=fixture()
    rng=np.random.default_rng(8)
    data={}
    for b in run.blocks(2016):
        days=(d>=np.datetime64(b.start_time,'D'))&(d<=np.datetime64(b.end_time,'D'))
        for h in run.prev.H:
            data['full',h,str(b)]={k:np.exp(.2*rng.normal(size=(sum(days),17))) for k in proj.PARENTS}
    def execute(release):
        out=run.outputs()
        run.branch('full',2016,panel,data,out,io.BytesIO(),release)
        return out
    a=execute(True)
    assert len(a['ledger'])==390
    panel.loc[panel.date>='2016-01-01','rv']=77.
    data['full',22,'2016']['XP'][:]=5.
    b=execute(False)
    assert a['coeff']==b['coeff'] and not b['ledger']
    assert len(b['fit'])==105
    for row in b['fit']:
        assert row['residual']<=1.e-10


@pytest.mark.parametrize('channel','SVA')
def test_decision(channel):
    rows=[]
    groups=[]
    for rule in proj.PARENTS+proj.MODELS:
        for period in run.blocks(2016):
            other='A' if channel!='A' else 'S'
            value={channel+'R':.8,other+'R':.2}.get(rule,1.)
            rows.append(dict(rule=rule,h=5,branch='full',block=str(period),loss=value))
        for i in range(17):
            groups.append(dict(rule=rule,h=5,key=i,axis='ticker',branch='full',dq=value/17))
    inputs=dict(ledger=pd.DataFrame(rows),groups=pd.DataFrame(groups))
    def positive():
        return run.decision(inputs).set_index('signal').loc[channel,'passed']
    assert positive()
    for c in list(proj.PARENTS)+proj.controls(channel):
        ix=inputs['ledger'].rule==c
        inputs['ledger'].loc[ix,'loss']=.7
        assert not positive()
        inputs['ledger'].loc[ix,'loss']=1.
