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


def ordinary(p,sig,generate,horizon=4,keys='ABCD'):
    results={}
    shape=p.close.shape[:2]
    selected={}
    for k in keys:
        selected[k]=[np.zeros(shape,int),*[np.full(shape,np.nan) for _ in range(3)]]
    for slot,y,s,masks in generate:
        for key,mask in zip(keys,masks):
            assigned,o,r,z=selected[key]
            hit=(assigned==0)&mask
            assigned[hit]=slot+3
            o[hit]=p.open[:,:,slot][hit]
            r[hit]=y[hit]
            z[hit]=(s[key] if isinstance(s,dict) else s)[hit]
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


def clock_rows(p):
    from series05.verify_loss import previous
    fast=previous(p)
    clocks={}
    for t in range(1,41,3):
        price=p.close[:,:,t:t+3]
        clocks[t]=np.where(np.isfinite(price).all(2),np.log(price[:,:,2]/p.open[:,:,t]),np.nan)
    pooled=np.stack([clocks[t] for t in range(7,41,3)],1).reshape(-1,fast.shape[1])
    m=old_median(pooled)[::12]
    s=robust(pooled)[::12]
    def rows():
        for t in range(7,41,3):
            y=clocks[t]
            sigma=robust(y)
            other=clocks[t-6]+clocks[t-3]
            all_ok=fast&(sigma>0)&(s>0)&np.isfinite(other)&(y<0)
            a=all_ok&(y<old_median(y)-3*sigma)
            b=all_ok&(2*y<other-6*s)
            yield t,y,dict(A=sigma,B=s,C=sigma,D=s),(a,b,a&b,all_ok&(y<m-3*s))
    return rows()


def verify268(p,sig):
    return ordinary(p,sig,clock_rows(p))


def verify269(p,sig):
    def rows():
        for t,y,scale,masks in clock_rows(p):
            d=masks[0]
            a,b,c=[np.zeros_like(d) for _ in range(3)]
            for i,j in zip(*np.where(d)):
                if i<20:
                    continue
                a[i,j]=y[i-1,j]<0 and np.any(p.close[i-1,j,t+3:t+9]>=p.open[i-1,j,t])
                w=y[i-20:i,j]
                b[i,j]=np.isfinite(w).all() and (w>0).sum()>=13 and w.sum()>0
                sub=np.s_[i-3:i+1,j,t-3:t+3]
                u,v,h,q=(p.low[sub]*p.volume[sub]).sum(axis=1)
                c[i,j]=u<v<h and h>q
            yield t,y,scale['A'],(a,b,c,d)
    return ordinary(p,sig,rows())


def verify270(p,sig):
    def generate():
        for start,y,scale,masks in clock_rows(p):
            d=masks[0]
            empty=np.zeros_like(d)
            a=d&(p.close[:,:,12]<p.close[:,:,0]) if start==10 else empty
            b=d if start>25 else empty
            c=d&(p.close[:,:,42]<p.open[:,:,37]) if start==40 else empty
            regular=[np.zeros_like(d) for _ in range(3)]
            for j in range(d.shape[1]):
                for i in range(p.first+(-3*j)%42,len(d),42):
                    m=(i-p.first+3*j)//42
                    for k,t in enumerate([10,28+3*(m%5),40]):
                        regular[k][i,j]=t==start
            yield start,y,scale['A'],(a,b,c,d,*regular)
    entries=ordinary(p,sig,generate(),keys='ABCDTUV')
    first_night(p)
    return entries


def first_night(p):
    primary=p.proof
    def proof(key,book,report):
        primary(key,book,report)
        a=[0,0]
        b=[0,0]
        for r in book:
            if not r['q']:
                continue
            d,j=int(r['day']),int(r['j'])
            day=p.open[p.first+d+1,j]
            v=day[np.isfinite(day)][0]
            z=amount(v,int(r['q']),0)-amount(r['mark'],int(r['q']),0)
            move=integer(z) if z>=0 else -integer(-z)
            i=int(d>=p.split)
            a[i]+=move
            b[i]+=int(r['net'])-move
        assert [x/100 for x in a]==report['first_gap'] and [x/100 for x in b]==report['no_first']
    p.proof=proof


def verify271(p,sig):
    raw=np.zeros(p.close.shape[:2],int)
    y,s=[np.full(raw.shape,np.nan) for _ in range(2)]
    for a,z,scale,cases in clock_rows(p):
        if 28<=a<40:
            selected=(raw==0)&cases[0]
            raw[selected]=a
            y[selected]=z[selected]
            s[selected]=scale['A'][selected]
    valid=np.isfinite(p.close[:,:,1:28]).all(2)&(p.close[:,:,1]<p.close[:,:,0])
    active=reserve(p,(raw>0)&valid,4)
    slot=np.where(active,raw+6,2)
    o=np.full(y.shape,np.nan)
    ok=np.zeros_like(active)
    later=slot.copy()
    lost=np.zeros_like(active)
    for i,j in zip(*np.where(active)):
        a=raw[i,j]
        o[i,j]=p.open[i,j,a]
        data=p.close[i,j]
        ok[i,j]=all(v<data[0] for v in data[1:28])
        steps=np.flatnonzero(data[a+5:43:3]<data[a+2])
        if not len(steps):
            lost[i,j]=True
        else:
            later[i,j]+=3*steps[0]
    entries={}
    for k,accepted in zip('ABCD',(ok,active&~ok,active&~lost,active)):
        assert np.array_equal(active[p.first:],sig[k+'signal'])
        assert np.array_equal(accepted[p.first:],sig[k+'accept'])
        for label,v in [('reference',o),('scale',s),('shock',y)]:
            assert np.allclose(sig[k+label],np.where(active,v,np.nan)[p.first:],
                               equal_nan=True,rtol=0,atol=1.e-12)
        assert np.isposinf(sig[k+'target']).all() and (sig[k+'weight']==1).all()
        assert (sig[k+'anchor']==224).all()
        entries[k]=(later if k=='C' else slot)[p.first:]
    install_proof(p)
    return entries


def filtered(p,sig,generate):
    data=dict(sig)
    keep={k:np.zeros(p.close.shape[:2],bool) for k in 'ABC'}
    def rows():
        chosen=np.zeros_like(keep['A'])
        for t,y,scale,masks in generate:
            d=masks[-1]
            for k,filter_ in zip('ABC',masks):
                keep[k]|=filter_&d&~chosen
            chosen|=d
            yield t,y,scale,[d]*4
    for k in keep:
        data[k+'accept']=sig[k+'signal']
    result=ordinary(p,data,rows())
    for k,b in keep.items():
        assert np.array_equal(b[p.first:]&sig[k+'signal'],sig[k+'accept'])
    prior=p.proof
    def proof(key,book,report):
        prior(key,book,report)
        a,b=[0,0],[0,0]
        n=0
        for r in book[book['q']>0]:
            d,j=int(r['day']),int(r['j'])
            h,t=divmod(int(r['sell']),54)
            f=d+p.first
            if int(r['q'])*100<=p.scenario.participation*p.volume[f,j,int(r['buy'])]:
                a[int(d>=p.split)]+=int(r['net'])
                if int(r['q'])*100<=p.scenario.participation*p.volume[f+h,j,t]:
                    b[int(d>=p.split)]+=int(r['net'])
                    n+=1
        assert report['clear']==[v/100 for v in a]
        assert report['both_clear']==[v/100 for v in b] and n==report['unloaded']
    p.proof=proof
    return result


def verify272(p,sig):
    def generate():
        w={}
        m={}
        for h in range(1,41,3):
            w[h]=(p.low[:,:,h:h+3]*p.volume[:,:,h:h+3]).sum(2)
            m[h]=old_median(w[h])
        for h,y,s,cases in clock_rows(p):
            d=cases[0]
            a=w[h]>m[h]*2
            b=np.logical_and.reduce([(w[t]<m[t])&(w[h]>2*w[t]) for t in (h-6,h-3)])
            v=p.low[:,:,h:h+3]*p.volume[:,:,h:h+3]
            c=(v[:,:,2]>v[:,:,1])&(v[:,:,2]>v[:,:,0])
            yield h,y,s['A'],(a,b,c,d)
    return filtered(p,sig,generate())
