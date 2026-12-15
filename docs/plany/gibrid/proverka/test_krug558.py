import krug558 as m
from krug558 import np,pd
from scipy.integrate import quad
from scipy.special import ndtr
import pytest

def test_filter_integrate():
    w=np.array([.5,-.4,np.nan,.3,.2,-.7])
    for phi,lam in [(.74,.52),(.88,1.),(0.,0.)]:
        states=m.filter_path(w,phi,lam)
        for t in range(1,len(w)+1):
            ids=np.flatnonzero(np.isfinite(w[:t]))
            cov=lam**2*phi**abs(ids[:,None]-ids[None,:])+(1-lam**2)*np.eye(len(ids))
            loading=lam*phi**(t-1-ids)
            gain=np.linalg.solve(cov,loading)
            mu=loading@gain
            np.testing.assert_allclose(states[t,:2],[gain@w[ids],1-mu],atol=1.e-14)
            if lam==1 and np.isfinite(w[t-1]):np.testing.assert_array_equal(states[t,:2],states[t,2:4])
            for h in m.H:
                a=phi**(h+1)
                val=quad(lambda u:ndtr(a*(gain@w[ids])+np.sqrt(1-a*a*mu)*u)*np.exp(-u*u/2)/np.sqrt(2*np.pi),-12,12,epsabs=1.e-13,epsrel=1.e-13)[0]
                assert abs(m.X(*states[t,:2],a)-(val-.5))<2.e-14
    assert np.all(m.filter_path(w,0.,0.)[:,0]==0)

def synthetic():
    days=pd.bdate_range('2014-06-09','2015-03-31')
    p=pd.MultiIndex.from_product([m.TICKERS,days],names=['ticker','date']).to_frame(index=False)
    r=np.random.default_rng(42)
    p['rv']=np.exp(r.normal(0,.1,len(p))+np.sin(np.arange(len(p))*.1))
    p['jump']=p.rv*.05
    return p

def test_time():
    p=synthetic();cut=pd.Timestamp('2015-02-05')
    q=pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1))
    def run(v):return m.features(m.calibrate(v,'synth'),q)
    orig=run(p)
    pd.testing.assert_frame_equal(run(p[p.date<cut]),orig,check_exact=True)
    altered=p.copy();altered.loc[p.date>=cut,['rv','jump']]=0.
    pd.testing.assert_frame_equal(run(altered),orig,check_exact=True)
    d=pd.Timestamp('2015-02-04')
    gap=run(p[~(p.date.eq(d)&p.ticker.eq('AFLT'))])
    assert gap.loc[1:,'miss22'].eq(1).all() and gap.loc[1:,'v22'].eq(0).all()
    assert gap.loc[0,'miss22']==0
    q['date']=m.BAD+pd.Timedelta(days=1)
    result=run(p)
    assert result.loc[result.ticker.eq('IRAO'),'miss5'].item()==1
    assert result.loc[result.ticker.eq('IRAO'),'miss22'].item()==0
    assert result.loc[~result.ticker.eq('IRAO'),'miss22'].eq(1).all()
    q['date']=m.START
    initial=run(p)
    assert initial.x5.eq(0.).all() and initial.miss22.eq(1).all()

def test_warm(monkeypatch):
    monkeypatch.setattr(m.earlier,'legacy_fit',lambda p,cut:None)
    monkeypatch.setattr(m.earlier,'controls',lambda q,legacy:(None,np.ones(len(q))))
    y=pd.DataFrame(dict(date=pd.bdate_range(m.START,periods=25),h=1,ticker='AFLT',B=1.,rv=0.,target_jump=0.))
    y['tp']=y.date.shift(-1)
    for k in m.K:y[f'x{k}']=y[f'v{k}']=0.
    cold=m.fit(y,y.tp.iloc[21]);assert not cold[1]
    warm=m.fit(y,y.tp.iloc[22]);assert warm[2][1,'AFLT']==22
    a=m.decide(y,warm)
    assert np.all(a[0]==.5) and np.all(a[2]==.5)
    y.loc[y.tp>=y.tp.iloc[22],'rv']=888
    assert m.fit(y,y.tp.iloc[22])[1]==warm[1]
    assert np.all(m.decide(y,cold)[0]==1.)
    with pytest.raises(AssertionError):m.read_raw('2100-01-01')

def test_equation():
    assert m.equation(0,0,np.nan,np.nan)==(0.,0.,True)
    assert m.equation(100,50,.01,.5)==(0.,0.,True)
    assert m.equation(100,50,.5,.1)==(.5,1.,False)
    r=dict(c=1.,d=.5,H=1.,G=100.)
    assert m.optimize(r,[],'P')['beta']==1.98
    assert m.optimize(dict(r,c=0.),[],'P')['beta']==0.
    assert m.optimize(dict(r,G=-100.),[],'T')['beta']==-1.98*1.5
