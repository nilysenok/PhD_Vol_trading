import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue694 as proj, screen694 as run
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





@pytest.mark.parametrize('k','SVA')
def test_additive(k):
    rng=np.random.default_rng(697)
    a=rng.uniform(size=(20,17,3))*3
    a[0]=0.
    a[1,:,0]=1.
    v,z=proj.parts(a,k)
    np.testing.assert_allclose(v+z,a)
    assert not z[1,:,0].any()
    b=rng.normal(size=(20,17))
    d=lambda x:proj.base.derivatives(b,x[:,:,0],'V')
    for full,left,right in zip(d(a),d(v),d(z)):
        np.testing.assert_allclose(full,left+right,atol=1.e-12)
    out=run.outputs()
    parts,frac=proj.statistics({},k,a,list(range(17)),out)
    p=rng.random(7)
    assert sum(x[0]*(p*p).sum() for x in frac)==pytest.approx((p*p).sum())
    with pytest.raises(ValueError,match='support'):
        proj.statistics({},k,np.zeros_like(a),list(range(17)),out)


def test_logit():
    rng=np.random.default_rng(13)
    d=np.column_stack([np.ones(24),rng.random((24,3))])
    a,b=rng.uniform(size=(2,24))
    a[5]=b[5]=0.
    for mode in 'RE':
        x,res=proj.gate(d,a,b,mode)
        assert res<1.e-10
        mass=a+b
        target=b
        if mode=='E':
            target=b/np.where(mass>0.,mass,1.)*mass.sum()/23
            mass=(mass>0.)*mass.sum()/23
        gradient=d.T@(mass/(1.+np.exp(-d@x))-target)
        gradient[1:]+=22.*x[1:]
        np.testing.assert_allclose(gradient,0.,atol=1.e-9)


def test_equal_profiles():
    x=np.ones((4,17,3))
    w=features(x,x)
    b=np.random.default_rng(6).normal(size=(17,3,4))
    fits={k:([b,b],.99,np.zeros((3,4))) for k in proj.MODELS}
    out=proj.log_shapes(w,fits)
    np.testing.assert_allclose(out['VR'][0],out['VL'][0],atol=1.e-12)
    with pytest.raises(ValueError,match='indistinguishable'):
        proj.check_distances({},w,fits,dict(distance=[]))
    assert out['AR'][2].all()
    assert abs(out['SR'][1]).max()==pytest.approx(np.log(2.))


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
    assert len(a['support'])==1530
    assert len(a['gate'])==90
    coeff=pd.DataFrame(a['coeff'])
    for k in 'SVA':
        for mode in 'LE':
            np.testing.assert_array_equal(coeff[coeff.rule==k+mode].iloc[:,6:].values,
                                          coeff[coeff.rule==k+'R'].iloc[:,6:].values)
    panel.loc[panel.date>='2016-01-01','rv']=77.
    data['full',22,'2016']['XP'][:]=5.
    b=execute(False)
    assert a['coeff']==b['coeff'] and not b['ledger']
    assert len(b['fit'])==585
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




def test_cold_exact():
    a=np.ones((7,17,3))
    zeros=np.zeros((17,3,4))
    single=([zeros],None,None)
    double=([zeros,zeros],np.full(3,.5),np.zeros((3,4)))
    fits={k:(single if k in proj.DIRECT else double) for k in proj.MODELS}
    for y,c in proj.forecast(a,a,fits).values():
        np.testing.assert_array_equal(y,a)
        assert not c.any()

def test_identical_gates_keep_identical_maps():
    rng=np.random.default_rng(697)
    xp=np.exp(rng.normal(size=(4,17,3)))
    w=features(xp,np.ones_like(xp))
    b=rng.normal(size=(17,3,4))
    b[:,:,:2]=0.
    single=([b],None,None)
    double=([b,b*.5],np.full(3,.5),np.zeros((3,4)))
    fits={k:(single if k in proj.DIRECT else double) for k in proj.MODELS}
    out=proj.log_shapes(w,fits)
    for k in proj.CHANNELS:
        assert abs(out[k+'R'][0]).max()>.1
        for j in ('E','L'):
            np.testing.assert_array_equal(out[k+'R'][0],out[k+j][0])
        np.testing.assert_array_equal(out[k+'C'][0],0.)
