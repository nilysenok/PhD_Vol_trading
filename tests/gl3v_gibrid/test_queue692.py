import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue692 as proj, screen692 as run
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




def test_history():
    names,panel,d=fixture()
    dates=d[d>=np.datetime64('2015-01-01')]
    xp=np.random.default_rng(692).random((len(dates),17,3))+1.
    end=dates[-1]+np.timedelta64(1,'D')
    v,a,vt,y=proj.archive(panel,names,dates,xp,end)
    w,rank=proj.feature_rows(v,a,dates)
    for j in (0,15,32,55,120,len(dates)-1):
        vv,aa,_,_=proj.archive(panel[panel.date<pd.Timestamp(dates[j])],names,dates[:j],xp[:j],dates[j])
        old,n=proj.feature_rows(vv,aa,dates[j:j+1])
        assert n[0]==rank[j]
        for k in proj.MODELS:
            np.testing.assert_array_equal(proj.design(w)[k][j],proj.design(old)[k][0])
    snapshot=proj.design(w)
    xp[100:]=77.
    panel.loc[panel.date>=pd.Timestamp(dates[100]),'rv']=13.
    v2,a2,*_=proj.archive(panel,names,dates,xp,end)
    other=proj.design(proj.feature_rows(v2,a2,dates)[0])
    for k in proj.MODELS:
        np.testing.assert_array_equal(snapshot[k][:101],other[k][:101])


def test_signals():
    raw=np.ones((2,17,4))
    raw[0,0]=[2.,3.,1.,6.]
    raw[1,2]=[1.,2.,3.,0.]
    x,n=proj.feature_rows(np.array([1,2]),raw,np.arange(1,4))
    w=proj.design(x)
    np.testing.assert_array_equal(n,[0,1,2])
    assert w['SR'][1,0,3]==0.
    assert w['SR'][1,1,3]==pytest.approx(.2)
    assert w['VR'][1,0,3]==pytest.approx(1/3)
    assert w['VR'][2,2,3]<0
    assert w['AR'][1,0,3]==pytest.approx(.8)
    np.testing.assert_array_equal(w['AR'][1],w['AE'][2])
    assert w['SR'][2,2,1]==-0.5


def test_normal_equations():
    rng=np.random.default_rng(42)
    a=rng.uniform(-1.,1.,(25,17,4))
    r=rng.uniform(.25,2.,(25,17,3))
    w={k:a for k in proj.MODELS}
    b,t,e=proj.fit(w,r)['SR']
    assert e<=1.e-9
    for j in range(3):
        diff=(a*b[:,j,:]).sum(2)-r[:,:,j]+1.
        grad=(diff[:,:,None]*a).sum(0)/17.
        np.testing.assert_allclose(grad+22.*(b[:,j]-t[j]),0.,atol=1.e-12)
        np.testing.assert_allclose(grad.sum(0)+22.*t[j],0.,atol=1.e-12)
    with pytest.raises(ValueError,match='indistinguishable'):
        proj.check_distances({},w,proj.fit(w,r),dict(distance=[]))
    fits=proj.fit(w,r)
    fits['VR'][0][:]=1.e3
    val,cap=proj.factors(w,fits)['VR']
    assert cap.any() and val.max()==2. and val.min()==.5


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
