"""Match actual fills on both clocks and reconstruct the path partitions."""
import numpy as np
from series07.verify_final import flow_check
from series08.verify_horizon import earliest_net
from .verify_prices import basis,assignment,usual,prepare


def partition(p,x,y):
    records=lambda z:{(a['day'],a['j']):a for a in z if a['q']}
    a,b=records(x),records(y)
    z=np.zeros((2,6,2),np.int64)
    for key in a.keys()|b.keys():
        r,s=a.get(key),b.get(key)
        d,j=key
        t=z[int(d>=p.split)]
        if r is None:
            t[3]+=[1,s['net']]
            continue
        if s is None:
            t[0]+=[1,r['net']]
        else:
            t[1+int(r['buy']==s['buy'])]+=[1,r['net']-s['net']]
        last=min(int(r['sell']),51)
        hit=(p.close[p.first+d,j,int(r['buy']):last]>=r['center']).any()
        t[4+int(hit)]+=[1,r['net']]
    return z/[1,100]


def validate(p,sig,events,limited=False,reference=None,approved=None,initial=None):
    clocks={k:fn if isinstance(fn,np.ndarray) else assignment(p,fn) for k,fn in events.items()}
    clocks['W']=usual(p)
    entries=prepare(p,sig,clocks,lambda p,k,i,j,b,t,cfg:b+6,reference,approved)
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k,r in b.items():
            first=(clocks['T'] if initial is None else initial)[p.first+r['day'],r['j']]
            if limited:
                first=np.where(first<=r['buy']-cfg.delay,first,0)
            assert np.array_equal(r['initial'],np.zeros(len(r)) if k=='W' or (k=='U' and initial is None) else first)
            if k in 'WU':
                continue
            assert np.array_equal(partition(p,r,b['T']),v[k]['composition'])
            if k=='T':
                continue
            for key in ('TWU' if 'U' in b else 'TW'):
                t=v[k][key]
                flow_check(p,r,b[key],t,cfg)
                pre=earliest_net(r,p.split)-earliest_net(b[key],p.split)
                assert [pre/100,(r['net'].sum()-b[key]['net'].sum()-pre)/100]==t['cash']
    p.prove_pairs=prove
    return entries


def eligibility(p,h,k):
    lo,mid,hi,o,c=basis(p,h)
    use=np.isfinite(p.close[:,:,h-9:h]).all(2)&(99*o>100*c)
    if k=='A':
        return use&(hi>=o)&(lo<=o)&(mid>=200*(hi-lo))&(lo>c)
    if k=='B':
        history=p.close[:,:,h-9:h-3]
        return use&(history[:,:,:5]>history[:,:,5:]).all(2)&(lo>c)&(mid>=o)
    if k=='C':
        return use&(hi>=o)&(lo+hi<=2*o)&(99*lo>100*c)&(c<lo)
    return use


def verify379(p,sig):
    return validate(p,sig,{k:lambda p,h,k=k:eligibility(p,h,k) for k in 'ABCT'})


def references(p,h):
    y=p.close[:,:,h-9:h-3]
    v=p.volume[:,:,h-9:h-3]
    lo,mid,hi,o,c=basis(p,h)
    active=(np.isfinite(p.close[:,:,h-9:h]).all(2)&(v>0).all(2)&(c<lo)&(o>=lo)&(hi>=o))
    levels={k:np.full(active.shape,np.nan) for k in 'ABCT'}
    for i,j in zip(*np.where(active)):
        prices,qty=y[i,j].tolist(),v[i,j].tolist()
        pairs=sorted(zip(prices,qty),key=lambda a:a[0])
        total=sum(qty)
        seen=0
        for price,w in pairs:
            seen+=w
            if seen>=total/2:
                levels['A'][i,j]=price
                break
        levels['B'][i,j]=min(sum(prices[:3]),sum(prices[3:]))/3
        idx=qty.index(max(qty))
        if idx<3 and sum(qty[:3])>sum(qty[3:]):
            levels['C'][i,j]=prices[idx]
        levels['T'][i,j]=mid[i,j]
    return levels


def verify380(p,sig):
    from .verify_prices import close_hit
    target={t:references(p,t) for t in range(10,44,3)}
    events={k:lambda p,h,k=k:99*target[h][k]>100*p.close[:,:,h-1] for k in 'ABCT'}
    entries=validate(p,sig,events,True)
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        for k,r in b.items():
            z=np.zeros((2,2,2),np.int64)
            for x in r:
                d,j=int(x['day']),x['j']
                t=int(x['buy'])-cfg.delay
                i=p.first+d
                ref=target[t][k][i,j] if k!='W' else x['center']
                assert np.isclose(x['basis'],ref,atol=1.e-12,rtol=0,equal_nan=True)
                hit=close_hit(p,i,j,t+cfg.delay,ref) if x['q'] else -1
                assert x['crossed']==hit
                if x['q']:
                    z[int(d>=p.split),int(0<=hit<x['sell'])]+=[1,x['net']]
            if k!='W':
                assert np.array_equal(v[k]['recovered'],z/[1,100])
    p.prove_pairs=prove
    return entries


def verify384(p,sig):
    from .verify_prices import standard
    from audit import amount,integer
    refs={k:np.zeros(p.close.shape[:2],int) for k in 'ABCT'}
    for t in range(45,9,-1):
        m=standard(p,t)
        if (45-t)%6==0:
            refs['C'][m]=t
        if (t-10)%3==0:
            refs['T'][m]=t
            if (t-10)%6==0:
                refs['A'][m]=t
            if t>=16:
                refs['B'][m]=t
    entries=validate(p,sig,refs,True)
    return with_timing(p,entries,'T','ABC')


def with_timing(p,entries,ref,keys):
    from audit import amount,integer
    prior=p.prove_pairs
    def prove(b,v,cfg):
        prior(b,v,cfg)
        baseline={(a['day'],a['j']):a for a in b[ref] if a['q']}
        for k in keys:
            if ref=='U':
                assert np.array_equal(partition(p,b[k],b[ref]),v[k]['instant'])
            sums=np.zeros((2,3),np.int64)
            for x in b[k]:
                y=baseline.get((x['day'],x['j']))
                if not x['q'] or y is None or x['buy']==y['buy']:
                    continue
                q=min(x['q'],y['q'])
                m=sums[int(x['day']>=p.split)]
                for sign,t in ((1,x),(-1,y)):
                    cost=amount(t['o'],q,cfg.bp)
                    sale=amount(t['x'],q,-cfg.bp)
                    m+=sign*np.array([-integer(cost)-integer(cost/2000),
                                       integer(sale)-integer(sale/2000),t['net']])
            sums[:,2]-=sums[:,:2].sum(1)
            assert np.array_equal(sums/100,v[k]['timing'])
    p.prove_pairs=prove
    return entries
