

"""Reconstruct the maximum reserve and the later observed deadlines."""
import numpy as np
from audit import integer,amount
from series03.verify_orders import up
from series04.verify import reserve
from .verify_wait import base,protect,confirm
from .verify_prior import cash330
from .verify_sales import compare


def verify332(p,sig):
    raw=base(p)
    dates=reserve(p,raw[0],8)
    n=reserve(p,up(p)[2],5)
    def slot(key,i,j,h):
        return h,True
    entries=protect(p,sig,raw,'X',slot,{})
    old=p.submitted
    template=dict(sig)
    for k in 'ABCTU':
        assert np.all(sig[k+'anchor']==440)
        template[k+'anchor']=sig['Xanchor']
    entries.update(protect(p,template,(dates,*raw[1:]),'ABCTU',slot,{}))
    current=p.submitted
    p.submitted=lambda row,k,*args:(old if k=='X' else current)(row,k,*args)
    def event(i,j):
        hits=np.flatnonzero(n[i:i+4,j])
        return i+int(hits[0]) if len(hits) else -1
    def expected(k,i,j,o,q,cost,cfg,limit):
        assert entries[k][i-p.first,j]+cfg.delay<=44
        if k in 'XU':
            return limit
        t=event(i,j)
        if k=='T' or t==-1:
            return 224
        f=p.close[t+1,j,1]
        if k=='A':
            if np.isfinite(f) and p.close[t+1,j,0]>f:
                return 278+(t-i)*54
            return 224
        if k=='B' or not np.isfinite(f) or f<p.close[t,j,45]:
            return 62+(t-i)*54
        return 224
    p.expected=expected
    def prove(b,v,cfg):
        for k,r in b.items():
            deposit=np.zeros(2)
            events=np.zeros((4,3),np.int64)
            end={}
            for x in r:
                d,j=int(x['day']),x['j']
                assert x['release']==d+(4 if k=='X' else 8) and end.get(j,-1)<d
                end[j]=x['release']
                day=event(p.first+d,j) if k!='X' and x['q'] else -1
                assert x['nday']==(-1 if day<0 else day-p.first)
                if x['q']:
                    assert x['buy']<45 and d+int(x['sell'])//54<=x['release']
                    part=int(d>=p.split)
                    deposit[part]+=int(x['net'])/100
                    for date in range(d+1,d+int(x['sell'])//54+1):
                        deposit[part]-=x['debit']*p.rf[date]/100
                    if day>=0:
                        marked=integer(amount(p.close[day,j,45],int(x['q']),0))
                        paid=amount(x['o'],int(x['q']),cfg.bp)
                        first=marked-integer(paid)-integer(paid/2000)
                        events[day-p.first-d]+=[1,first,int(x['net'])-first]
            assert np.allclose(v[k]['adjusted'],deposit,atol=1.e-6,rtol=0)
            for name,col,scale in zip(('by_lag','early','late'),events.T,(1,100,100)):
                assert np.array_equal(v[k][name],col/scale)
            if k in 'ABC':
                cash330(p,r,b['T'],v[k])
                compare(p,r,b['T'],v[k])
                compare(p,r,b['U'],v[k]['long'])
        keep={(r['day'],r['j']) for r in b['T']}
        only=[r for r in b['X'] if (r['day'],r['j']) not in keep]
        z=v['T']
        assert z['only']==len(only) and z['edge']==sum(int(r['day'])>=len(p.days)-8 for r in only)
        assert z['count_omitted']==sum(r['q']>0 for r in only)
        assert z['omitted']==sum(int(r['net']) for r in only)/100
        assert z['retained_delta']==(sum(b['T']['net'])-sum(b['X']['net'])+round(100*z['omitted']))/100
    p.prove_pairs=prove
    return entries
