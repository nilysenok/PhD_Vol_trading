import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue688 as proj, screen688 as run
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



@pytest.mark.parametrize('k','SVAJK')
def test_matrix(k):
    rng=np.random.default_rng(688)
    a=rng.random((8,17,3))
    r=a.reshape(8,51)
    w=features(.2+a,.3+rng.random(a.shape)).reshape(8,51,4)
    m=proj.moments(w,r)
    P=proj.neighbors()[k]
    b=rng.normal(size=(51,4))
    v=(w*b).sum(-1)
    for mode in 'RLE':
        M,q=proj.system(m,P,mode)
        np.testing.assert_allclose(M,M.T,atol=1.e-12)
        direct=(1-r)*v/2.+(1+r)*v**2/8.
        value=direct.sum()
        for i,j in zip(*np.where(np.triu(P)>0)):
            d=v[:,i]-v[:,j]
            other=(r[:,j]-r[:,i])*d/2 if mode!='E' else 0.
            coeff=r[:,j]+r[:,i] if mode!='L' else 2.
            value+=P[i,j]*np.sum(other+coeff*d*d/8.)
        got=.5*np.einsum('i,ij,j',b.ravel(),M,b.ravel())-np.sum(b.ravel()*q)
        assert got==pytest.approx(value/17.,abs=1.e-9,rel=1.e-11)
        B,c,error=proj.solve(M,q,mode)
        assert error<=1.e-9
        assert np.square(B-c).sum()+np.square(c).sum()==pytest.approx(
            np.square(B).sum()-np.square(B.sum(0)).sum()/18.)
        np.testing.assert_allclose(np.einsum('ij,j->i',M,B.ravel())+22*(B-c).ravel(),q,atol=1.e-9)


def test_timing():
    names,panel,d=fixture()
    v,y=calendar(panel,names,d[160:190],d[190],True)
    assert np.isnat(v[-1]).all() and (v[~np.isnat(v)]<d[190]).all()
    assert np.isnan(y[d[160:190]==d[168],names.index('T01')]).all()
    assert not (v[:,0]==np.datetime64('2015-01-20')).any()


def test_bounds():
    w=np.ones((2,17,3))
    fits=proj.fit(np.empty((0,17,3,4)),np.empty((0,17,3)))
    assert np.array_equal(proj.forecast(w,w,fits)['VR'][0],w)
    fits['VR'][0][:,:,0]=[1.e4,-1.e4,0.]
    f,c=proj.forecast(w,w,fits)['VR']
    np.testing.assert_array_equal(f[0,0],[2.,.5,1.])
    assert c.sum()==68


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
    assert len(a['ledger'])==360
    panel.loc[panel.date>='2016-01-01','rv']=77.
    data['full',22,'2016']['XP'][:]=5.
    b=execute(False)
    assert a['coeff']==b['coeff'] and not b['ledger']
    assert len(b['fit'])==95
    for row in b['fit']:
        assert row['residual']<=1.e-9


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
