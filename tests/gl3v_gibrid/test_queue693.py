import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue693 as proj, screen693 as run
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




@pytest.mark.parametrize('k','SVAUKJ')
def test_matrix(k):
    rng=np.random.default_rng(625)
    r=rng.random((8,17))
    r[1]=0.
    r[3,:5]=0.
    b=rng.normal(size=r.shape)
    d=rng.normal(size=r.shape)
    f,g,h=proj.derivatives(b,r,k)
    step=1.e-5
    fp,gp,_=proj.derivatives(b+step*d,r,k)
    fm,gm,_=proj.derivatives(b-step*d,r,k)
    assert np.linalg.eigvalsh(h).min()>=-1.e-12
    assert (fp-fm)/(2*step)==pytest.approx((g*d).sum(),abs=1.e-8)
    np.testing.assert_allclose((gp-gm)/(2*step),np.einsum('sij,sj->si',h,d),atol=1.e-9)
    if k!='U':
        assert np.all(g[1]==0.)
        assert proj.derivatives(b+1.,r,k)[0]==pytest.approx(f)
        assert proj.derivatives(b,r*2.,k)[0]==pytest.approx(f*(1. if k in 'SK' else 2.))
    if k=='A':
        pair=2.*(r[:,:,None]*np.expm1((b[:,None,:]-b[:,:,None])*.5)).mean((1,2)).sum()
        assert f==pytest.approx(pair)
    if k in 'VA':
        x=np.log(1.+r)
        x-=x.mean(1,keepdims=True)
        np.testing.assert_allclose(proj.derivatives(x,1.+r,k)[1],0.,atol=1.e-12)


def test_weight():
    r=np.ones((2,17))
    r[1,0]=9.
    x=np.log(r.mean(0))[None,:]*np.ones_like(r)
    x-=x.mean(1,keepdims=True)
    for k in 'VA':
        np.testing.assert_allclose(proj.derivatives(x,r,k)[1].mean(0),0.,atol=1.e-12)
    assert proj.derivatives(x,r,'S')[1].mean(0)[0]==pytest.approx(1/17-(1/81+9/89)/2,abs=1.e-13)
    u=proj.derivatives(0.*r,r,'U')[1]@proj.CENTER
    for k in 'VAJ':
        np.testing.assert_allclose(proj.derivatives(0.*r,r,k)[1],u,atol=1.e-12)


def test_projected():
    rng=np.random.default_rng(696)
    w=rng.normal(size=(10,17,4))
    r=rng.uniform(size=(10,17))
    for k in ('AR','VR','SR','AL','SG','SD','VE','VC'):
        b,t,e=proj.solve(proj.prepare(w,k),r,k)
        assert e<=1.e-10
        if k=='SG':
            np.testing.assert_array_equal(b[2],t)
        if k=='SD':
            assert np.all(t==0.)
        if k in ('VE','VC'):
            assert abs(b[:,2:]).max()<1.e-11
    x=np.ones((2,17,3))
    fits=proj.fit(np.empty((0,17,3,4)),x[:0])
    fits['VR'][0][0,:,:]=500.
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
