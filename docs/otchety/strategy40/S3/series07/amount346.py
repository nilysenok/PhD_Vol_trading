"""One price string, two independent unit calculations and two window medians."""
from decimal import Decimal,localcontext,ROUND_HALF_EVEN
import numpy as np


def units(price,raw,scale):
    assert np.isfinite(price) and price>0 and np.isfinite(raw) and 0<=raw<2**53
    count=int(raw)
    assert raw==count and scale in (1,5000)
    px=Decimal(str(float(price)))
    with localcontext() as ctx:
        ctx.prec=64
        a=int((100*px*(Decimal(count)/scale)).to_integral_value(rounding=ROUND_HALF_EVEN))
    num,den=px.as_integer_ratio()
    b,r=divmod(num*count*100,den*scale)
    if 2*r>den*scale or (2*r==den*scale and b%2):
        b+=1
    assert a==b and 0<=a<2**51
    return a


def measure(d,base,v,raw,tickers):
    import rules346,peer346
    assert len(tickers)==17 and tickers.count('VTBR')==1
    shifts=np.array([5000 if s=='VTBR' else 1 for s in tickers])
    np.testing.assert_array_equal(v,np.where(raw>0,raw/shifts,np.nan))
    c,o=d['hour_c'],d['hour_o']
    present=np.isfinite(c)
    np.testing.assert_array_equal(present,np.isfinite(o))
    np.testing.assert_array_equal(present,np.isfinite(raw))
    assert np.all(o[present]>0)
    money=np.full(c.shape,-1,dtype=np.int64)
    for j in range(17):
        loc=present[:,:,j]
        money[:,:,j][loc]=[units(p,q,int(shifts[j])) if q!=0 else -1
                for p,q in zip(c[:,:,j][loc],raw[:,:,j][loc])]
    a,b=rules346.compute(money),peer346.compute(money)
    np.testing.assert_array_equal(a,b)
    ok=a[:,2]>=0
    assert np.array_equal(ok,(a>=0).all(1))
    scope=np.zeros_like(base)
    scope[1:]=base[1:]&d['row'][1:,None]&d['k'][:-1]
    obs=scope&ok
    assert obs.sum()>=.9*scope.sum()>0,'coverage below 90%'
    coverage=dict(rights=scope.sum(0).tolist(),ok=obs.sum(0).tolist(),
        eligible=int(obs.sum()),full=ok[d['row']].sum(0).tolist(),scale=True,
        eligible_date=int(obs.any(1).sum()),ticker=list(tickers))
    a.setflags(write=False)
    b.setflags(write=False)
    return dict(hourly346=a,other346=b),coverage
