"""One real order after two disjoint departures separated by a close at the earlier centre."""
import numpy as np
from book import charge,price
from .select import GROUPS,PAIRS,VARIABLE,MATCH,FILES,checks,coverage,early,detail as describe
from .corridor import TIMES,window,departure,install,preparation,regular


def clocks(p):
    a,b,c,f,r=[np.zeros(p.close.shape[:2],int) for _ in range(5)]
    first=[np.full(f.shape,np.nan) for _ in range(3)]
    for h in TIMES:
        values=window(p,h)
        current=departure(p,h,values)
        ok=(r>0)&(r<h-3)
        a[ok&current&(a==0)]=h
        c[ok&current&(r<h-9)&(c==0)]=h
        morning=departure(p,h,(*first,*values[3:]))
        b[ok&morning&(f<=19)&(b==0)]=h
        fresh=(f==0)&current
        f[fresh]=h
        for layer,w in zip(first,values):
            layer[fresh]=w[fresh]
        if h<43:
            for t in range(h,h+3):
                r[(f>0)&(r==0)&(p.close[:,:,t]>=first[1])]=t
    return dict(A=a,B=b,C=c,T=f,W=regular(p)),r,first


def rules(p):
    days,reset,first=clocks(p)
    out=install(p,days,early)
    l,m,u=[np.where(out['B'].signal,z,np.nan) for z in first]
    end=p.band['B'][3]
    p.band['B']=l,m,u,end
    out['B'].reference,out['B'].scale,out['B'].shock=m,u-l,end-m
    p.extra_fields.extend([('initial','i2'),('reset','i2')])
    def prepare(p,k,a,cfg,earlier):
        preparation(p,k,a,cfg,earlier)
        i,j=p.first+a['day'],a['j']
        a['initial']=0 if k=='W' else days['T'][i,j]
        a['reset']=reset[i,j] if k in 'ABC' else 0
    p.prepare=prepare
    return out


def common(p,x,y,cfg):
    earlier={(r['day'],r['j']):r for r in y if r['q']}
    sums=np.zeros((2,3),np.int64)
    for r in x[x['q']>0]:
        s=earlier.get((r['day'],r['j']))
        if s is None:
            continue
        assert r['buy']>s['buy']
        q=int(min(r['q'],s['q']))
        def pair(t):
            out,fee=charge(q,price(t['x'],-cfg.bp))
            return sum(charge(q,price(t['o'],cfg.bp))),out-fee
        a,b=pair(r)
        c,d=pair(s)
        sums[int(r['day']>=p.split)]+=[c-a,b-d,r['net']-s['net']-(c-a+b-d)]
    return sums/100


def detail(p,b,arr,cfg):
    out=describe(p,b,arr,cfg)
    for k in 'ABC':
        out[k]['timing']=common(p,b[k],b['T'],cfg)
    return out


def power(k,s):
    t=s['extra'][k]
    z=t['composition']
    return coverage(s,'TW') and min(z[:,1,0])>=20 and min(z[:,3,0])>=10
