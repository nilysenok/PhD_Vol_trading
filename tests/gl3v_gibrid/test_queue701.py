import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue701 as proj, screen701 as run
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


def test_support():
    names,panel,d=fixture()
    q=panel[panel.date<'2015-04-01'].copy()
    out=run.outputs()
    orig=proj.profile(q,names,{},out)
    p=out['profiles']
    for i,rec in enumerate(p):
        vals=q[q.ticker==names[i]]
        y=vals.rv.values
        assert rec['nphi']==len(y)-1-2*int(i in (0,4))
    q.loc[(q.ticker=='IRAO')&q.date.eq('2015-01-20'),'rv']=1.e12
    np.testing.assert_array_equal(orig,proj.profile(q,names,{},run.outputs()))
    for bad in [q.assign(rv=1.),q[q.date<'2014-08-01']]:
        with pytest.raises(ValueError):
            proj.profile(bad,names,{},run.outputs())


def test_entropy():
    x=np.arange(17)/9.-2.
    w=np.exp(x[:,None]+x[None,:])*(1.-np.eye(17))
    np.testing.assert_allclose(proj.max_entropy(w.sum(1)),w,atol=1.e-12)
    allsame=proj.graphs(np.zeros(17),np.ones(17))
    for a in allsame.values():
        np.testing.assert_allclose(a,allsame['SR'],atol=1.e-12)
    w=np.zeros((1,17,3,4))
    fits=proj.base.fit(w[:0],w[:0,:,:,0])
    with pytest.raises(ValueError,match='indistinguishable'):
        proj.check_distances({},w,fits,run.outputs())


@pytest.mark.parametrize('k',['SR','VG','AC'])
def test_solve(k):
    rng=np.random.default_rng(42)
    a=proj.graphs(rng.normal(size=17),rng.normal(size=17))
    w=a[k]
    one=np.ones(17)
    h=np.diag(rng.uniform(size=17))
    g=rng.normal(size=17)
    x,stats=proj.solve(g,h,w)
    b=stats['b0']
    M=h+22*(np.eye(17)+proj.lap(w))
    ext=np.block([[M,one[:,None]],[one[None,:],np.zeros((1,1))]])
    d=np.linalg.solve(ext,np.r_[g-b*h.sum(1),0.])[:-1]
    np.testing.assert_allclose(x-b,d,atol=1.e-12)
    y,_=proj.solve(g,h,a['SE'])
    rhs=22.*proj.mv(proj.lap(a['SE'])-proj.lap(w),y-b)
    diff=np.linalg.solve(ext,np.r_[rhs,0.])[:-1]
    np.testing.assert_allclose(x-y,diff,atol=1.e-12)
    assert np.linalg.norm(diff)<=np.linalg.norm(rhs)/22.+1.e-12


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


@pytest.mark.parametrize("yr",[2016,2018])
def test_branch(monkeypatch,yr):
    from models_v2.gl3v.gibrid import screen698,screen699
    names,panel,d=fixture(yr)
    rng=np.random.default_rng(8)
    data={}
    for b in run.blocks(yr):
        days=(d>=np.datetime64(b.start_time,'D'))&(d<=np.datetime64(b.end_time,'D'))
        for h in run.prev.H:
            data['full',h,str(b)]={k:np.exp(.2*rng.normal(size=(sum(days),17))) for k in proj.PARENTS}
    prior=screen698.outputs()
    screen698.branch('full',yr,panel,data,prior,io.BytesIO(),False)
    monkeypatch.setattr(proj.prior,'archive',lambda k:pd.DataFrame(prior[k]))
    second=screen699.outputs()
    screen699.branch('full',yr,panel,data,second,io.BytesIO(),False)
    monkeypatch.setattr(proj,'archive',lambda k:pd.DataFrame(second[k]))
    def execute(release):
        out=run.outputs()
        run.branch('full',yr,panel,data,out,io.BytesIO(),release)
        return out
    a=execute(True)
    assert len(a['ledger'])==78*len(list(run.blocks(yr)))
    panel.loc[panel.date.dt.year>=yr,'rv']=77.
    data['full',22,str(yr)]['XP'][:]=5.
    b=execute(False)
    assert a['coeff']==b['coeff'] and not b['ledger']
    assert len(b['fit'])==21*len(list(run.blocks(yr)))
    assert a['profiles']==b['profiles'] and a['networks']==b['networks']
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
