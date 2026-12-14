import numpy as np
import pandas as pd
import pytest
import tail as v


def data():
    days=pd.bdate_range('2014-06-02',periods=220)
    frame=pd.MultiIndex.from_product([v.TICKERS,days],names=['ticker','date']).to_frame(index=False)
    return frame.assign(rv=1.),days


def test_boundaries():
    x,d=data()
    x.loc[(x.ticker=='AFLT')&x.date.eq(d[57]),'rv']=8.
    x=x.loc[~((x.ticker=='AFLT')&x.date.eq(d[59]))]
    p=v.pairs(x)
    for h in v.H:
        q=p[(p.ticker=='AFLT')&(p.h==h)].set_index('date')
        assert np.isnan(q.age[d[57]]) and q.age[d[58]]==0 and q.age[d[60]]==1
        assert q.tp[d[57-h]]==d[57]
        assert q.R[d[57-h]]==8.
        assert q.age[d[90]]==31
    before=v.fit(p,d[57])
    after=v.fit(p,d[58])
    for h in v.H:
        assert before['m'][h]==(0.,0.,0.)
        assert after['m'][h]==(4.,4.,4.)
    assert before['max_tp']==d[56]


def test_empty_zero_bad():
    x,d=data()
    x.loc[x.date.eq(d[70])&x.ticker.eq('AFLT'),'rv']=0
    x.loc[x.date.eq(v.BAD)&x.ticker.eq('IRAO'),'rv']=500
    p=v.pairs(x)
    assert v.fit(p,d[-1])['zeros']==3
    assert p.loc[(p.ticker=='AFLT')&p.date.eq(d[71]),'B'].isna().all()
    assert p.loc[p.ticker=='IRAO','age'].isna().all()
    model=v.fit(p,d[0])
    q=p[p.date.eq(d[50])]
    for ar in v.predict(q,model):
        assert np.all(ar==1.)


def test_ties_and_identity():
    x,d=data()
    x.loc[x.date.eq(d[50]),'rv']=4
    p=v.pairs(x)
    m=v.fit(p,d[60])
    assert m['m'][1][0]==0.
    q=p.loc[p.date.eq(d[65])]
    a,b=v.predict(q,m)
    np.testing.assert_allclose(a,np.repeat(b[:,None],3,axis=1))
    other=v.control.fit(p,d[60],5)
    np.testing.assert_allclose(b,v.control.predict(q,other,5))


def test_coexceedance():
    x,d=data()
    for j,z in enumerate([8.,16.]):
        x.loc[x.ticker.eq(v.TICKERS[j])&x.date.eq(d[60]),'rv']=z
    x.loc[x.ticker.eq('ALRS')&x.date.eq(d[90]),'rv']=7.
    x.loc[x.ticker.eq('ALRS')&x.date.eq(d[120]),'rv']=12.
    x=x[~(x.ticker.eq('MTLR')&x.date.eq(d[120]))]
    p=v.pairs(x)
    m=v.fit(p,d[130])
    assert m['m'][1][0]==pytest.approx((8+3+8)/3)
    assert m['m'][1][2]>0
    z=p[(p.ticker=='AFLT')&p.h.eq(1)&p.date.eq(d[130])]
    _,_,prob,sev=v.predict(z,m,details=True)
    assert prob[0,0]==prob[0,2]
    assert 3<sev[0,0]<8


def test_quarter():
    q=pd.DataFrame(dict(tp=pd.to_datetime(['2015-01-03','2015-01-03','2015-02-20','2015-06-01']),R=[6.,8.,9.,15.],I=1))
    m,star,s=v.severity(q)
    assert m==pytest.approx(19/3)
    assert star==pytest.approx((4*2/3+11/2)/(2/3+1/2))
    assert s==pytest.approx(max(star-4,11-star))


def test_invariance():
    x,d=data()
    x.loc[x.date.eq(d[59]),'rv']=14.
    x.loc[x.date.eq(d[87]),'rv']=6.
    q=pd.DataFrame(dict(date=d[102],ticker='AFLT',h=v.H))
    def run(u):
        p=v.pairs(u)
        j=v.features(u,q,p)
        m=v.fit(p,d[91])
        return v.predict(j,m,details=True)
    a=run(x)
    x.loc[x.date.ge(d[102]),'rv']=1.e12
    for test in [run(x),run(x[x.date.lt(d[102])])]:
        for before,after in zip(a,test):
            np.testing.assert_array_equal(before,after)


def test_maturity_and_posterior():
    x,d=data()
    x.loc[x.date.isin(d[[57,58,87,111]])&x.ticker.eq('AFLT'),'rv']=30.
    p=v.pairs(x)
    h=22
    q=p[(p.ticker=='AFLT')&p.h.eq(h)]
    train=q.loc[q.tp.lt(d[115])&q.R.notna()]
    model=v.fit(p,d[115])
    q=q.loc[q.date.eq(d[130])]
    _,_,post,_=v.predict(q,model,details=True)
    age=q.age.item()
    assert age==18
    w=[1/(1+abs(np.log1p(age)-np.log1p(r.age))) if np.isfinite(r.age) else 0. for r in train.itertuples()]
    numerator=sum(a*int(y>4) for a,y in zip(w,train.R))
    assert post[0,1]==pytest.approx((numerator+22*model['coeff']['AFLT',h][3])/(sum(w)+22))


def test_unready():
    from check import mixture
    base=pd.DataFrame(dict(C=[1.,2.],D=[.01,.03],M=[.8,1.4],w=[.4,.6],L=[.03,.04],f_harj=[.02,.08]))
    u=base.w*base.f_harj+(1-base.w)*base.L
    base['H152_P22']=base.C*(base.M*u+base.D)
    X=np.full((2,3),.05)
    for k in range(3):
        F,B,beta=mixture(base,X,np.array([False,True]),k)
        assert F[0]==base.H152_P22[0] and B[0]==0. and (beta[0]==0).all()
        assert F[1]==pytest.approx(base.H152_P22[1]+beta[1,k]*(.05-u[1]))
        assert (beta[1]>0).sum()==1
