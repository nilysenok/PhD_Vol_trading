"""Compare half-open positions independently on the full development clock."""
import pandas as pd
import numpy as np
from series07.verify_wait import base,protect
from series07.verify_final import flow_check
from .verify_prices import standard,assignment
from .verify_select import validate


def overlap(p,x,y):
    counts=np.zeros((2,5),np.int64)
    spans={}
    for r in y:
        if r['q']:
            h=54*int(r['day'])
            spans.setdefault(r['j'],[]).append((h+int(r['buy']),h+int(r['sell'])))
    for r in x:
        if r['q']:
            t=54*int(r['day'])
            a,b=t+int(r['buy']),t+int(r['sell'])
            n=sum(max(0,min(v,b)-max(u,a)) for u,v in spans.get(r['j'],[]))
            assert 0<=n<=b-a
            z=counts[int(r['day']>=p.split)]
            z[:3]+=[b-a,n,int(n>0)]
            z[3 if n else 4]+=r['net']
    return counts/[1,1,1,100,100]


def joined(p,entry,key,days,extra):
    old,daily=p.prove_pairs,p.attempted
    p.attempted=lambda k,*args:k!=key and daily(k,*args)
    def prove(b,v,cfg):
        old({k:r for k,r in b.items() if k!=key},v,cfg)
        for r in b[key]:
            d,j=int(r['day']),r['j']
            h=entry[key][d,j]
            assert r['known_at']==d*54+h and r['release']==d+days
            assert not r['initial'] and r['hit']==-1 and not r['early_due']
            assert r['buy']==h+cfg.delay
            assert all(np.isnan(r[t]) for t in ('floor','center','roof'))
        for k in 'ABCT':
            assert np.array_equal(overlap(p,b[k],b[key]),v[k]['overlap'])
        extra(b,v,cfg)
    p.prove_pairs=prove
    return entry


def verify401(p,sig):
    z=pd.DataFrame(p.close[:,:,45]).shift()
    band=z.rolling(50)
    dev=band.std()
    diff=z-band.mean()
    level={k:((dev>0)&m).values for k,m in zip('ABC',(diff>dev,abs(diff)<=dev,diff<-dev))}
    x=protect(p,sig,base(p),'X',lambda k,i,j,h:(h,True),{})
    del p.proof
    t=assignment(p,standard)
    entry=validate(p,sig,dict({k:t*m for k,m in level.items()},T=t))
    entry.update(x)
    def extra(b,v,cfg):
        w=b['W']
        for k,m in level.items():
            r=w[m[p.first+w['day'],w['j']]&(w['q']>0)]
            assert len(r)==v[k]['n_regular']
            flow_check(p,b[k],r,v[k]['ordinary'],cfg)
            both=np.zeros(2,int)
            for a in r:
                i=int(a['day'])+p.first
                h,u=divmod(int(a['sell']),54)
                if np.isfinite(p.market[i,a['buy'],0]+p.market[i+h,u,0]):
                    both[int(a['day']>=p.split)]+=1
            assert np.array_equal(both,v[k]['observed'])
    return joined(p,entry,'X',4,extra)


def verify402(p,sig):
    from series03.verify_orders import recovery,check
    from .verify_select import with_timing
    z,s,u,_=recovery(p)
    check(p,sig,'H',z,s,u)
    assert np.all(sig['Hanchor']==62) and np.all(sig['Hweight']==1)
    raw=pd.DataFrame(np.log(p.close[:,:,45]/p.market[:,45,3,None]))
    fall=(s>0)&(z<-2.5*s)
    diff=raw.diff().values
    clocks={k:np.zeros_like(u,int) for k in 'ABCT'}
    for t in range(43,9,-3):
        for i,j in zip(*np.where(standard(p,t))):
            if i<p.first:
                continue
            clocks['T'][i,j]=t
            if u[i-1,j]:
                clocks['A'][i,j]=t
            if fall[i-2:i,j].all() and diff[i-1,j]<=0:
                clocks['B'][i,j]=t
            if u[i-1,j] or not (s[i-2:i,j]>0).all() or not np.isfinite(diff[i-2:i,j]).all():
                continue
            earlier=p.close[i,j,t-9:t-3]/p.market[i,t-9:t-3,3]
            start=p.open[i,j,t-3]/p.market[i,t-3,0]
            current=p.close[i,j,t-1]/p.market[i,t-1,3]
            if np.isfinite(earlier).all() and current<min(earlier)<=start<=max(earlier):
                clocks['C'][i,j]=t
    entry=with_timing(p,validate(p,sig,clocks),'T','ABC')
    entry['H']=np.where(u,46,2)[p.first:]
    assert np.array_equal(sig['Hentry'],entry['H'])
    def extra(b,v,cfg):
        for k in 'ABCT':
            flow_check(p,b[k],b['H'],v[k]['H'],cfg)
            lookup={(r['day'],r['j']):r['net'] for r in b[k] if r['q']}
            out=np.zeros((2,3),np.int64)
            for x in b['H']:
                a=int(x['day'])+1
                if x['q'] and (a,x['j']) in lookup:
                    out[int(a>=p.split)]+=[1,lookup[a,x['j']],x['net']]
            assert np.array_equal(out/[1,100,100],v[k]['yesterday'])
    return joined(p,entry,'H',1,extra)
