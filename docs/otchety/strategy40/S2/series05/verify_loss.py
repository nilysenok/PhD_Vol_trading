"""Independent first-drop calendars for morning purchases."""
import numpy as np
import pandas as pd
from series03.verify import impulses,block
from .verify import reserve,confirm


def previous(p):
    e=pd.DataFrame(p.close[:,:,45]).shift()
    band=e.rolling(50)
    return (e>band.mean()+band.std()).values&(band.std().values>0)


def rebuild(p,sig,events,strong):
    x,s,_=next(impulses(p))
    hit=p.close[:,:,0]>p.close[:,:,1]
    for k,raw in zip('ABCD',events):
        chosen=reserve(p,block(p,raw)&strong,5)
        confirm(p,sig,k,x,s,np.roll(chosen,1,0)&hit)
    return dict.fromkeys('ABCD',2)


def verify230(p,sig):
    _,_,shock=next(impulses(p))
    y=pd.DataFrame(p.close[:,:,45])
    good=(y<y.shift()).values&(y.shift().rolling(6).count().values==6)
    up=good&(y.shift()>y.shift(6)).values
    a=up&(y*y<y.shift(6)*y.shift()).values
    b=up&(y<y.shift().rolling(5).min()).values
    c=good&(y.diff().shift().rolling(3).min()>0).values&(y<y.shift(4)).values
    return rebuild(p,sig,(a,b,c,good&shock),previous(p))


def verify231(p,sig):
    from check_signals import robust
    from series02.verify import old_median
    y=pd.DataFrame(p.close[:,:,45])
    z=np.log(y/y.shift(3)).values
    sd=robust(z)
    flag=(y.rolling(5).count().values==5)&(z<0)&(y.diff().values<0)&(sd>0)&(z<old_median(z)-sd)
    selected=block(p,flag)&np.roll(previous(p),2,0)
    e=np.roll(reserve(p,selected,5),1,0)&(p.close[:,:,1]<p.close[:,:,0])
    x,s,_=next(impulses(p))
    a,b,c=[np.zeros_like(e) for _ in range(3)]
    for i,j in zip(*np.where(e)):
        w,r,u,v,last=p.close[i-5:i,j,45]
        a[i,j]=v<u and last/v<v/u
        b[i,j]=r>w>last and r>u>v>last and min(u/r,v/u,last/v)**2>=last/r
        c[i,j]=last<u<v<r
    for k,m in zip('ABCD',(a,b,c,e)):
        confirm(p,sig,k,x,s,e,m)
    return dict.fromkeys('ABCD',2)


def subset(p,sig,raw,masks,rise=None):
    x,s,_=next(impulses(p))
    chosen=block(p,raw)&(previous(p) if rise is None else rise)
    e=np.roll(reserve(p,chosen,5),1,0)&(p.close[:,:,1]<p.close[:,:,0])
    confirm(p,sig,'D',x,s,e)
    for k,m in zip('ABC',masks):
        confirm(p,sig,k,x,s,e,e&np.roll(m,1,0))
    return dict.fromkeys('ABCD',2)


def verify232(p,sig):
    from series04.verify_path import sectors
    y=pd.DataFrame(p.close[:,:,45])
    m=pd.Series(p.market[:,45,3])
    source=impulses(p)
    x=next(source)[0]
    r,_,event=next(source)
    raw,b,c=[np.zeros_like(event) for _ in range(3)]
    gain=np.log(y.shift()/y.shift(21)).sub(np.log(m.shift()/m.shift(21)),axis=0).values
    for g in sectors():
        for j in g:
            raw[:,j]=np.isfinite(x[:,g].sum(1)+gain[:,j])&(x[:,j]<0)&(r[:,j]<0)
            b[:,j]=sum(x[:,j]<x[:,h] for h in g)==len(g)-1
            c[:,j]=(gain[:,j]>0)&(2*r[:,j]+gain[:,j]<0)
    a=event&(m.diff().values[:,None]>0)
    return subset(p,sig,raw,(a,b,c))


def verify233(p,sig):
    from series02.verify import old_median
    m=pd.Series(p.market[:,45,3]).shift().values[:,None]
    y=pd.DataFrame(p.close[:,:,45]).shift().values
    source=impulses(p)
    x=next(source)[0]
    v,s,_=next(source)
    raw=(x<0)&(v<0)&(s>0)&(v<old_median(v)-s)
    a,b,c=[np.zeros_like(raw) for _ in range(3)]
    for i,j in zip(*np.where(raw)):
        hourly=[np.log(p.close[i,j,h]/y[i,j])-np.log(p.market[i,h,3]/m[i,0]) for h in range(6,43,6)]
        if not np.isfinite(hourly).all():
            raw[i,j]=False
            continue
        low=min(hourly)
        a[i,j]=hourly.index(low) in (2,3,4) and low<v[i,j]
        b[i,j]=max(hourly)<0
        c[i,j]=min(hourly[:2])>0
    return subset(p,sig,raw,(a,b,c))


def verify234(p,sig):
    from check_signals import robust
    from series02.verify import old_median
    def extreme(x):
        s=robust(x)
        return (s>0)&(x<0)&(x<old_median(x)-1.5*s)
    y=pd.DataFrame(p.close[:,:,45])
    o=pd.DataFrame(p.open[:,:,1])
    path=np.log(y/o).rolling(2).sum()
    m=np.log(pd.Series(p.market[:,45,3]/p.market[:,1,0])).rolling(2).sum()
    v=path.sub(m,axis=0).values
    x=np.log(y/o.shift()).values
    raw=np.isfinite(v)&extreme(x)
    c=((o>=y.shift())&(y<y.shift())).values
    return subset(p,sig,raw,(2*path.values<x,extreme(v),c),np.roll(previous(p),1,0))


def verify235(p,sig):
    from series02.verify import old_median
    x,s,_=next(impulses(p))
    f=(x<0)&(s>0)&(x<old_median(x)-1.5*s)
    y=p.close[:,:,45]
    r=y/p.market[:,45,3,None]
    out=[np.zeros_like(f) for _ in range(4)]
    for t,j in zip(*np.where(f)):
        earlier=np.flatnonzero(f[:t,j])
        if not len(earlier):
            continue
        h=earlier[-1]
        if h<10 or h<t-60 or not np.isfinite(r[h-10:t+1,j]).all():
            continue
        peak=y[h-10:h,j].max()
        old=r[h-10:h,j].max()
        if y[t,j]>=peak:
            continue
        last=y[t-1,j]
        floor=y[h:t,j].min()
        out[3][t,j]=True
        out[0][t,j]=np.any(y[h:t,j]>=peak)
        out[1][t,j]=np.all(y[h:t,j]<peak) and last>floor and last>=(peak+floor)/2
        out[2][t,j]=last<peak and r[t-1,j]>=old
    taken=block(p,out[3])
    for k,m in zip('ABCD',out):
        orders=np.roll(reserve(p,taken&m,5),1,0)&(p.close[:,:,0]>p.close[:,:,1])
        confirm(p,sig,k,x,s,orders)
    return dict.fromkeys('ABCD',2)


def verify236(p,sig):
    from .verify import morning
    x,s,e=morning(p)
    a,b,c=[np.zeros_like(e) for _ in range(3)]
    y=pd.DataFrame(p.close[:,:,45]).shift(2)
    band=y.rolling(50)
    low=(y<band.mean()-band.std()).values&(band.std().values>0)
    for i,j in zip(*np.where(e)):
        f=p.close[i,:,1]
        o=p.open[i,:,1]
        members=[t for t in range(len(f)) if t!=j and np.isfinite(f[t]+o[t])]
        start,_,_,end=p.market[i,1]
        if len(members)<12 or not np.isfinite(start+end) or not f[j]<min(o[j],p.close[i,j,0]) or not np.isfinite(p.close[i,j,0]):
            e[i,j]=False
            continue
        a[i,j]=end>start
        b[i,j]=sum(f[t]>o[t] for t in members)>len(members)/2
        old=[t for t in members if low[i,t]]
        c[i,j]=len(old)>=2 and sum(f[t]>o[t] for t in old)>len(old)/2
    for k,v in zip('ABCD',(a,b,c,e)):
        confirm(p,sig,k,x,s,e,v)
    return dict.fromkeys('ABCD',2)


def verify237(p,sig):
    from .verify import morning
    from series04.verify_path import sectors
    x,s,e=morning(p)
    a,b,c,d=[np.zeros_like(e) for _ in range(4)]
    for i,j in zip(*np.where(e)):
        for group in sectors():
            if j not in group:
                continue
            def values(h):
                return np.array([p.close[i-1,h,45],*p.close[i,h,:2]])/p.close[i-2,h,45]
            r,u,v=values(j)
            h,m,n=sum(values(t) for t in group if t!=j)/(len(group)-1)
            if np.isfinite(r+u+v+h+m+n) and v<min(u,n):
                d[i,j]=True
                a[i,j]=r>h
                b[i,j]=r<h and m>n
                c[i,j]=min(h,m)<=n
    for k,v in zip('ABCD',(a,b,c,d)):
        confirm(p,sig,k,x,s,d,v)
    return dict.fromkeys('ABCD',2)


def verify238(p,sig):
    from fractions import Fraction
    from .verify import morning
    from series02.verify import old_median
    x,s,e=morning(p)
    f=p.low[:,:,1]*p.volume[:,:,1]
    g=p.low[:,:,0]*p.volume[:,:,0]
    f[f<=0]=np.nan
    g[g<=0]=np.nan
    w=np.log(p.high[:,:,1]/p.low[:,:,1])
    v,m,t=map(old_median,(f,f/g,w))
    a,b,c=[np.zeros_like(e) for _ in range(3)]
    for i,j in zip(*np.where(e)):
        if not (p.close[i,j,1]<p.close[i,j,0] and np.isfinite(v[i,j]+m[i,j]+t[i,j]+g[i,j]+f[i,j])):
            e[i,j]=False
            continue
        lo,hi,end=[Fraction(str(y[i,j,1])) for y in (p.low,p.high,p.close)]
        a[i,j]=2*f[i,j]<v[i,j]
        b[i,j]=f[i,j]>v[i,j] and hi>lo and end-lo<=(hi-lo)/4
        c[i,j]=f[i,j]/g[i,j]>2*m[i,j] and w[i,j]<=t[i,j]
    for k,z in zip('ABCD',(a,b,c,e)):
        confirm(p,sig,k,x,s,e,z)
    return dict.fromkeys('ABCD',2)


def hits(p):
    from .verify import morning
    x,s,e=morning(p)
    return x,s,e&(p.close[:,:,1]<p.close[:,:,0])


def verify239(p,sig):
    x,s,e=hits(p)
    a,b,c=[np.zeros_like(e) for _ in range(3)]
    for i,j in zip(*np.where(e)):
        f,z=p.close[i,j,1:3]
        l,r=p.low[i,j,1:3]
        h,k=p.high[i,j,1:3]
        v,u=p.volume[i,j,1:3]
        a[i,j]=z<f and r*u<l*v and k/r<h/l
        b[i,j]=l<=r and r*u>l*v
        c[i,j]=z<f and l<=r and h>=k and p.market[i,2,3]>p.market[i,1,3]
    for k,z in zip('ABCDU',(a,b,c,e,e)):
        confirm(p,sig,k,x,s,e,z)
    return dict(A=3,B=3,C=3,D=3,U=2)


def verify240(p,sig):
    x,s,e=hits(p)
    orders={k:np.full(e.shape,2) for k in 'ABCD'}
    for i,j in zip(*np.where(e)):
        c=p.close[i,j,:8]
        idx=p.market[i,:8,3]
        valid=range(2,next((u for u in range(2,8) if np.isnan(c[u])),8))
        orders['A'][i,j]=next((u+1 for u in valid if c[0]<=c[u]<p.close[i-1,j,45]),2)
        r=c/p.open[i,j,1]-idx/p.market[i,1,0]
        if r[1]<=0:
            orders['B'][i,j]=next((u+1 for u in valid if r[u]>0 and np.isfinite(r[1:u]).all()),2)
        for u in valid:
            if c[u]<=c[1] and c[u-1]>c[u] and (np.diff(c[1:u])>0).any():
                orders['C'][i,j]=u+1
                break
    for k,m in orders.items():
        confirm(p,sig,k,x,s,e,e if k=='D' else m>2)
    return {k:m[p.first:] for k,m in orders.items()}


def verify241(p,sig):
    from fractions import Fraction
    from statistics import median
    from audit import amount
    def past(i,j,k,value):
        v=[value[t,j,k] for t in range(i-40,i) if np.isfinite(value[t,j,k]+p.close[t,j,-1])]
        return median(v[-20:]) if len(v)>=20 else np.nan
    x,s,e=hits(p)
    accepted=np.zeros_like(e)
    cash=p.low*p.volume
    for i,j in zip(*np.where(e)):
        accepted[i,j]=past(i,j,8,cash)>past(i,j,2,cash)
    for k in 'ABCD':
        confirm(p,sig,k,x,s,e,accepted if k=='C' else e)
    def submitted(row,key,i,j,k,money,lot,cfg):
        guard=Fraction(str(p.close[i,j,1]))*201/200
        q=money//(guard*lot*(10000+cfg.bp)/10000)*lot
        if key=='B':
            volume=past(i,j,k,p.volume)
            if np.isnan(volume):
                assert row['status']=='no_budget' and not row['posted']
                return None
            shares=Fraction(str(min(p.volume[i,j,1],volume)))*cfg.participation*cfg.fraction/10000
            q=min(q,shares//lot*lot)
        assert q==row['posted']
        o=p.open[i,j,k]
        why=('sub_lot' if not q else 'no_open' if not np.isfinite(o)
             else 'guard' if Fraction(str(o))>guard else None)
        if why:
            assert row['status']==why
            return None
        assert row['route']=='market'
        return o,q
    p.submitted=submitted
    return {k:np.full(e[p.first:].shape,8 if k=='C' else 2) for k in 'ABCD'}
