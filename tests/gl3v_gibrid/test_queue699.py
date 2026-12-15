import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue699 as proj, screen699 as run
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


@pytest.mark.parametrize('constant',[0.,2.,None])
def test_constraints(constant):
    g=np.arange(17)*.2
    h=np.diag(np.linspace(.5,2.,17)) if constant is None else constant*np.eye(17)
    x,rows=proj.solve(g,h)
    a=np.ones(17)
    for k in 'SVA':
        b=x[k].mean()
        theta=x[k].sum()/18.
        np.testing.assert_allclose(theta**2+np.sum((x[k]-theta)**2),
                                   17*b*b/18.+np.sum((x[k]-b)**2))
        if k=='S':
            continue
        cov=np.stack([a,h.sum(1)]) if k=='A' and constant is None else a[None]
        target=rows[k]['b0']*cov.sum(1)
        full=np.block([[h+22.*np.eye(17),cov.T],[cov,np.zeros((len(cov),len(cov)))]])
        y=np.linalg.solve(full,np.r_[g,target])
        np.testing.assert_allclose(y[:17],x[k],atol=1.e-12)
    if constant is not None:
        np.testing.assert_array_equal(x['V'],x['A'])


def test_train(monkeypatch):
    from models_v2.gl3v.gibrid import queue698,screen698
    s,v,r=sample()
    w=features(1.+r,np.exp(.1*r))
    names=list(range(17))
    key=dict(branch='synthetic',block='fake')
    prior=screen698.outputs()
    orig=queue698.fit(w,r,s,key,names,prior)
    queue698.records(key,names,orig,len(s),prior)
    monkeypatch.setattr(proj,'archive',lambda k:pd.DataFrame(prior[k]))
    out=run.outputs()
    fits=proj.fit(w,r,s,key,names,out)
    assert len(out['audit'])==9
    for k in proj.CHANNELS:
        b=fits[k+'R'][0]
        np.testing.assert_array_equal(np.roll(b[:,:,0],1,axis=0),fits[k+'C'][0][:,:,0])
        np.testing.assert_array_equal(b[:,:,1],fits[k+'C'][0][:,:,1])
    proj.check_distances(key,w,fits,out)
    assert len(out['distance'])==27
    a,b=proj.actions(w,fits),queue698.actions(w,orig)
    for j,k in proj.OLD.items():
        np.testing.assert_array_equal(a[j][0],b[k][0])
    fits['VR']=fits['SR']
    with pytest.raises(ValueError,match='indistinguishable'):
        proj.check_distances(key,w,fits,out)
    prior['moments'][0]['g']+=1.
    with pytest.raises(AssertionError):
        proj.fit(w,r,s,key,names,run.outputs())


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
    fits=proj.base.fit(np.empty((0,17,3,4)),x[:0])
    fits['VR'][0][0,:,:]=500.
    fits['VR'][0][0,:,0]=-500.
    p,cap=proj.forecast(x,x,fits)['VR']
    np.testing.assert_allclose(np.log(p).sum(1),0.,atol=1.e-12)
    assert cap.all() and p.max()==pytest.approx(2.)


def test_branch(monkeypatch):
    from models_v2.gl3v.gibrid import screen698
    names,panel,d=fixture()
    rng=np.random.default_rng(8)
    data={}
    for b in run.blocks(2016):
        days=(d>=np.datetime64(b.start_time,'D'))&(d<=np.datetime64(b.end_time,'D'))
        for h in run.prev.H:
            data['full',h,str(b)]={k:np.exp(.2*rng.normal(size=(sum(days),17))) for k in proj.PARENTS}
    prior=screen698.outputs()
    screen698.branch('full',2016,panel,data,prior,io.BytesIO(),False)
    monkeypatch.setattr(proj,'archive',lambda k:pd.DataFrame(prior[k]))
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
