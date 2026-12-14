import numpy as np
import pandas as pd
import pytest
import memory as v


def panel():
    d=pd.bdate_range('2014-06-02',periods=290)
    p=pd.MultiIndex.from_product([v.TICKERS,d],names=['ticker','date']).to_frame(index=False)
    return p.assign(rv=np.random.default_rng(42).lognormal(size=len(p))),d


def test_lag():
    raw,d=panel()
    raw=raw.loc[~(raw.ticker.eq('AFLT')&raw.date.eq(d[57]))]
    p=v.pairs(raw)
    q=p[p.ticker.eq('AFLT')&p.date.eq(d[56])]
    for h in (0,1,5,22):
        row=q[q.h==h].iloc[0]
        assert row.tp==d[56+h+(h>0)]
        assert row.X==pytest.approx(np.log(raw.rv.iloc[55]))
        assert row.B==pytest.approx(raw.rv.iloc[34:56].mean())


def test_zero():
    raw,d=panel()
    raw.loc[raw.ticker.eq('AFLT')&raw.date.eq(d[100]),'rv']=0
    p=v.pairs(raw)
    assert p.loc[p.ticker.eq('AFLT')&p.date.between(d[101],d[122]),'B'].isna().all()
    assert p.loc[p.ticker.eq('AFLT')&p.date.eq(d[123]),'B'].notna().all()
    assert p.loc[p.ticker.eq('AFLT')&p.h.eq(22)&p.date.eq(d[78]),'rv'].item()==0
    assert v.fit(p,d[100])['zeros']==0
    assert v.fit(p,d[101])['zeros']==4


def test_empty_constant():
    raw,d=panel()
    raw.rv=1.
    p=v.pairs(raw)
    for end in [d[0],d[77],d[-1]]:
        m=v.fit(p,end)
        for key,(beta,a) in m['parameters'].items():
            assert (beta==0).all() and (a==1).all()
            assert m['stats'][key]['trust']==0.
    assert v.moment(np.array([1.,1.+1.e-13]),np.array([1.,2.])) is None


def test_units():
    raw,d=panel()
    r=raw.copy()
    r.loc[r.ticker.eq('IRAO')&r.date.eq(v.BAD),'rv']=1.e12
    a,b=[v.fit(v.pairs(z),d[-1]) for z in [raw,r]]
    for key in a['parameters']:
        np.testing.assert_array_equal(a['parameters'][key],b['parameters'][key])


def test_future():
    raw,d=panel()
    qry=pd.DataFrame(dict(ticker='AFLT',date=d[250],h=v.H))
    def run(r):
        m=v.fit(v.pairs(r),d[230])
        assert m['max_tp']==d[229]
        return v.predict(v.features(r,qry),m)
    before=run(raw)
    raw.loc[raw.date.ge(d[250]),'rv']=1.e10
    for after in [run(raw),run(raw[raw.date<d[250]])]:
        for old,new in zip(before,after):
            np.testing.assert_array_equal(old,new)


def test_one_name():
    raw,d=panel()
    x=raw[raw.ticker=='AFLT']
    p=v.pairs(x)
    model=v.fit(p,d[-1])
    co={}
    for h in (0,1,5,22):
        log=np.log(x.rv.to_numpy())
        co[h]=np.corrcoef(log[21:-h-2],log[22+h:-1])[0,1]
    for h in v.H:
        beta,a=model['parameters']['AFLT',h]
        np.testing.assert_allclose(beta,[co[0]**(h+1),co[h],co[h],0.],rtol=1.e-12,atol=1.e-14)
        q=p[(p.h==h)&p.B.gt(0)&p.tp.lt(d[-1])]
        mean=q.rv/q.B
        parent=(mean.sum()+22)/(len(q)+22)
        assert a[-1]==pytest.approx((mean.sum()+22*parent)/(len(q)+22))


def test_stability():
    x=np.arange(12,dtype=float)
    y=x.copy()
    blocks=np.repeat([1,2,3],4)
    d=v.shrink(v.moment(x,y),len(x),.1)
    assert v.stability(x,y,blocks,d,.1)==(3,1.)
    y[:8]=1.
    assert v.stability(x,y,blocks,d,.1)==(3,0.)
    assert v.stability(x,y,blocks%2,d,.1)==(2,0.)
