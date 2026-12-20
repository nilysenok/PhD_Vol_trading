"""Reconstruct the first eligible decision from time-ordered completed bars."""
import numpy as np
from series02.verify import old_median
from series04.verify import reserve
from check_signals import robust
from audit import integer,amount


def observations(p):
    for start in range(7,41,3):
        data=p.close[:,:,start:start+3]
        y=np.where(np.isfinite(data).all(axis=2),np.log(data[:,:,-1]/p.open[:,:,start]),np.nan)
        scale=robust(y)
        severe=(y<0)&(scale>0)&(y<old_median(y)-3*scale)
        yield start,y,scale,severe


def ordinary(p,sig,generate,horizon=4):
    results={}
    shape=p.close.shape[:2]
    selected={}
    for k in 'ABCD':
        selected[k]=[np.zeros(shape,int),*[np.full(shape,np.nan) for _ in range(3)]]
    for slot,y,s,masks in generate:
        for key,mask in zip('ABCD',masks):
            assigned,o,r,z=selected[key]
            hit=(assigned==0)&mask
            assigned[hit]=slot+3
            o[hit]=p.open[:,:,slot][hit]
            r[hit]=y[hit]
            z[hit]=s[hit]
    for k,(assigned,o,r,z) in selected.items():
        active=reserve(p,assigned>0,horizon)
        for label in ('signal','accept'):
            assert np.array_equal(active[p.first:],sig[k+label])
        for name,values in zip(('reference','shock','scale'),(o,r,z)):
            assert np.allclose(np.where(active,values,np.nan)[p.first:],sig[k+name],
                               atol=1e-12,rtol=0,equal_nan=True)
        assert np.isposinf(sig[k+'target']).all() and (sig[k+'weight']==1).all()
        assert (sig[k+'anchor']==horizon*54+8).all()
        results[k]=np.where(active,assigned,2)[p.first:]
    install_proof(p)
    return results


def install_proof(p):
    def proof(key,book,report):
        cfg=p.scenario
        early=np.zeros(2,np.int64)
        excess=np.zeros(2)
        count=np.zeros(2,int)
        changed=daily=conflict=0
        for r in book[book['q']>0]:
            i,j=int(r['day'])+p.first,int(r['j'])
            v=np.nan_to_num(p.volume[i-21:i+1,j]).astype(np.int64)
            current=np.gcd.reduce(v,axis=1)
            assert np.gcd.reduce(current[1:-1])*cfg.multiple==r['lot']
            changed+=int(np.gcd.reduce(current[1:-1])!=np.gcd.reduce(current[:-2]))
            daily+=int(current[-1]!=current[-2])
            conflict+=int(r['q']%current[-1]!=0)
            k=int(r['buy'])
            t=next((x for x in range(k+6,53) if np.isfinite(p.open[i,j,x])),None)
            if t is None:
                continue
            h,u=divmod(int(r['sell']),54)
            px=p.market[i,k,0]
            m=p.market[i,t,0]/px
            f=p.market[i+h,u,0]/px
            if not np.isfinite(m+f):
                continue
            q=int(r['q'])
            a=amount(r['o'],q,cfg.bp)
            b=amount(p.open[i,j,t],q,-cfg.bp)
            cash=integer(b)-integer(b/2000)-integer(a)-integer(a/2000)
            idx=int(r['day']>=p.split)
            count[idx]+=1
            early[idx]+=cash
            excess[idx]+=(r['net']-cash-r['debit']*(f-m))/100
        assert (changed,daily,conflict)==(report['changed'],report['daily_change'],report['conflict'])
        assert list(count)==report['observed'] and list(early/100)==report['hour']
        assert np.allclose(excess,report['beyond'],rtol=0,atol=1.e-6)
    p.proof=proof


def verify267(p,sig):
    def rows():
        for start,y,scale,hit in observations(p):
            a,b,c=[np.zeros_like(hit) for _ in range(3)]
            for i,j in zip(*np.where(hit)):
                path=p.close[i,j]
                a[i,j]=path[6]>path[0]
                b[i,j]=min(np.where(np.isfinite(path[start-6:start]),path[start-6:start],-np.inf))>path[0]
                high=p.high[i-1,j,1:53]
                c[i,j]=np.isfinite(high).all() and any(path[1:start]>high.max())
            yield start,y,scale,(a,b,c,hit)
    return ordinary(p,sig,rows())
