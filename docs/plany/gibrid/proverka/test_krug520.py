import numpy as np
import pandas as pd
import pytest
import krug520 as v


def panel():
    d=pd.bdate_range('2014-06-02',periods=140)
    p=pd.MultiIndex.from_product([v.TICKERS,d],names=['ticker','date']).to_frame(index=False)
    return p.assign(rv=1.),d


def test_scan():
    x=[5.,1.,4.,5.,4.,5.,2.,1.,6.,0.,5.,np.nan,9.,1.]
    b=np.ones(len(x))
    b[4:8]=20.
    age,r,start=v.scan(x,b)
    np.testing.assert_array_equal(age,[np.nan,-1,-1,0,1,2,3,-1,0,-1,0,np.nan,np.nan,-1])
    np.testing.assert_array_equal(start,[np.nan,0,0,1,0,0,0,0,1,0,1,np.nan,np.nan,0])
    np.testing.assert_array_equal(r[3:7],[0,0,1,1])


def test_cutoff():
    p,d=panel()
    p.loc[p.ticker.eq('AFLT')&p.date.isin(d[[60,61]]),'rv']=5.
    ledger=v.ledger(p)
    for stop,r,e,censored in [(60,0,0,0),(61,0,0,1),(62,1,0,1),(63,2,1,0)]:
        hazards,global_rate,counts=v.curves(ledger,d[stop])
        assert counts['AFLT']==dict(R=r,E=e,starts=e+censored,repeats=int(stop>=62),censored=censored)
    assert global_rate==.5
    np.testing.assert_array_equal(hazards,np.tile([0.,1.],(17,1)))


def test_missing():
    p,d=panel()
    p.loc[p.ticker.eq('AFLT')&p.date.eq(d[60]),'rv']=5.
    p.loc[p.ticker.eq('AFLT')&p.date.eq(d[61]),'rv']=np.nan
    counts=v.curves(v.ledger(p),d[90])[2]
    assert counts['AFLT']==dict(R=0,E=0,starts=1,repeats=0,censored=1)
    p.loc[p.ticker.eq('AFLT')&p.date.eq(d[61]),'rv']=0.
    counts=v.curves(v.ledger(p),d[90])[2]
    assert counts['AFLT']==dict(R=1,E=1,starts=1,repeats=0,censored=0)


def test_peers():
    p,d=panel()
    p.loc[p.ticker.eq('AFLT')&p.date.eq(d[60]),'rv']=5.
    q=pd.DataFrame(dict(ticker=['AFLT','ALRS'],date=d[61],h=5))
    a=v.queries(p,q,v.ledger(p))
    assert np.isnan(a.quiet.iloc[0]) and a.quiet.iloc[1]==1/16
    p=p.loc[~(p.ticker.eq('MTLR')&p.date.eq(d[60]))]
    a=v.queries(p,q,v.ledger(p))
    assert np.isnan(a.quiet.iloc[1])
    p=p.loc[~(p.ticker.eq('ALRS')&p.date.eq(d[60]))]
    a=v.queries(p,q,v.ledger(p))
    assert a.d.iloc[1]==d[59] and a.quiet.iloc[1]==0.


def test_age_and_transfer():
    q=pd.DataFrame(dict(ticker='AFLT',h=[1,5,22],age=1.,quiet=np.nan,repeats=2))
    rates=np.tile([0.,.1,.2],(17,1))
    m=v.signals(q,(rates,.3,{}))
    np.testing.assert_allclose(m[:,1],[.9*.8*.7**(h-1) for h in [1,5,22]])
    np.testing.assert_allclose(m[:,0],np.log(3))
    assert np.isnan(m[:,2]).all()
    assert np.isnan(v.signals(q,(rates,np.nan,{}))[:,1]).all()


def test_shrinkage():
    p,d=panel()
    for name in ['ALRS','AFLT']:
        p.loc[p.ticker.eq(name)&p.date.eq(d[60]),'rv']=5.
    p.loc[p.ticker.eq('AFLT')&p.date.eq(d[61]),'rv']=2.
    r,_,_=v.curves(v.ledger(p),d[62])
    np.testing.assert_allclose(r[:,0],[11/23,12/23]+[.5]*15)


def test_flat():
    r=np.arange(100,dtype=float)
    a,b,g,n=v.regression(r,np.full(100,.03),r)
    assert n==100 and g==0.
    assert v.regression(r,r,r*0)[2]==0.


def test_future():
    p,d=panel()
    p.loc[p.ticker.eq('AFLT')&p.date.isin(d[[39,60,78,87,98,99]]),'rv']=50.
    q=pd.DataFrame(dict(ticker=['AFLT','ALRS','AFLT'],date=d[100],h=[1,5,22]))
    def run(x):
        t=v.ledger(x)
        model=v.fit((v.pairs(x,t),t),d[80])
        z=v.queries(x,q,t)
        return v.predict(z,model),v.signals(z,model[1])
    orig,m=run(p)
    p.loc[p.date.ge(d[100]),'rv']=1.e9
    for new,n in [run(p),run(p[p.date.lt(d[100])])]:
        np.testing.assert_array_equal(m,n)
        for a,b in zip(orig,new):
            np.testing.assert_array_equal(a,b)


def test_broken():
    p,d=panel()
    p.date=p.date+(v.BAD-d[50])
    p.loc[p.ticker.eq('IRAO')&p.date.eq(v.BAD),'rv']=1.e8
    q=v.ledger(p)
    assert q.loc[q.ticker.eq('IRAO')&q.date.eq(v.BAD),'age'].isna().all()
