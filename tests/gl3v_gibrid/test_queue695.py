import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue695 as proj, screen695 as run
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


def test_causal():
    t,v,r=sample()
    frames,rows=proj.past(t,v,r)
    assert rows[22*3]['k']==0 and rows[23*3]['k']==1 and rows[-1]['k']==22
    assert rows[-1]['mature']==str(t[-1]-1)
    assert rows[-1]['first']==str(t[-45])
    r[10:]*=6.
    _,alt=proj.past(t,v,r)
    assert alt[:33*3]==rows[:33*3] and alt[33*3]!=rows[33*3]
    assert alt[:120]==proj.past(t[:40],v[:40],r[:40])[1]
    for m,op in frames:
        assert m[0]==1.
        for q in op.values():
            np.testing.assert_allclose(q[0],proj.P,atol=1.e-12)
    with pytest.raises(ValueError):
        proj.past(t,t[:,None,None]+np.zeros_like(r,dtype=int),r)


def mul(a,b):
    return np.einsum('ij,jk->ik',a,b)


def test_basis():
    rng=np.random.default_rng(33)
    basis=np.linalg.qr(proj.P[:,:16])[0]
    x=rng.normal(size=17)
    c=np.eye(17)+np.outer(x,x)
    q,m=proj.operators(c[None])
    for u in [basis,mul(basis,np.linalg.qr(rng.normal(size=(16,16)))[0])]:
        raw=mul(mul(u,np.linalg.inv(mul(mul(u.T,c),u))),u.T)
        np.testing.assert_allclose(m['A'][0],raw*16*q[0]/np.trace(raw),atol=1.e-12)
    order=rng.permutation(17)
    _,a=proj.operators(c[order][:,order][None])
    for key in m:
        np.testing.assert_allclose(a[key][0],m[key][0][order][:,order],atol=1.e-12)
    assert abs(m['A']-m['V']).max()>1.e-3
    assert abs(m['V']-m['S']).max()>1.e-3
    _,a=proj.operators(np.eye(17)[None]*4)
    for k in a:
        np.testing.assert_allclose(a[k][0],proj.P/4.,atol=1.e-12)


def test_gradient():
    t,v,r=sample()
    rng=np.random.default_rng(55)
    w=rng.normal(size=(*r.shape,4))
    fits,rows=proj.fit(w,r,t,v)
    frames,_=proj.past(t,v,r)
    for k in 'SVA':
        for mode in 'RLGDC':
            rule=k+mode
            b,c,err=fits[rule]
            assert err<=1.e-10
            for j,(m,ops) in enumerate(frames):
                if mode=='L':
                    m=np.ones_like(m)
                x=proj.prepare(w,rule)[:,:,j]
                y=(x*b[:,j]).sum(2)
                res=mul(r[:,:,j],proj.P)-m[:,None]*(mul(y,proj.P))
                u=np.einsum('tij,tj->ti',ops[k],res)
                score=np.einsum('tij,ti,t->ij',x,u,m)/17.
                if mode=='G':
                    np.testing.assert_allclose(score.sum(0),22.*c[j],atol=1.e-10)
                else:
                    np.testing.assert_allclose(score,22.*(b[:,j]-c[j]),atol=1.e-10)
    for rule,other in proj.MATCH.items():
        np.testing.assert_array_equal(fits[rule][0],fits[other][0])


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
    fits,_=proj.fit(np.empty((0,17,3,4)),x[:0],s[:0],v[:0])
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
