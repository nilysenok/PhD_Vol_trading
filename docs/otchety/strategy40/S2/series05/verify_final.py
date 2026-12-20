"""Final calendar and cohort audits of the fifth series."""
import numpy as np
from .verify_loss import hits,previous,confirm


def verify252(p,sig):
    x,s,e=hits(p)
    strong=previous(p)
    d,t,c,u=[np.zeros_like(e) for _ in range(4)]
    for i in range(p.first,len(e)-4):
        if p.calendar[i].weekday()==2:
            for z in range(i,i-3,-1):
                if (p.calendar[i]-p.calendar[z]).days<=2:
                    d[i]|=strong[z]&~strong[z-1]
            d[i]&=~d[max(p.first,i-4):i].any(axis=0)
        for j in range(e.shape[1]):
            t[i,j]=strong[i,j] and (i-p.first+j)%6==0 and p.close[i,j,1]>=p.close[i,j,0]
    for j in range(e.shape[1]):
        past=[]
        for i in np.flatnonzero(e[:,j]):
            known=[v for end,v in past if end<i]
            if len(known)>=5:
                day=i+sorted(known[-5:])[2]
                if day+4<len(e) and not u[day-4:day+5,j].any():
                    c[i,j]=u[day,j]=True
            recovery=p.close[i:i+4,j,45]>=p.close[i,j,0]
            past.append((i+4,np.argmax(recovery)+1 if any(recovery) else 5))
    for k,m in zip('ABCDTU',(e,e,c,d,t,u)):
        confirm(p,sig,k,x,s,m)
    return dict.fromkeys('ABCDTU',2)


def verify253(p,sig):
    import pandas as pd
    from series04.verify_path import sectors
    x,s,e=hits(p)
    y=pd.DataFrame(p.close[:,:,45]).shift(2)
    band=y.rolling(50)
    hot=((y>band.mean()+band.std())&(band.std()>0)).values
    weak=(y<=band.mean()).values
    gain=(y/y.shift(20)).values
    p.peer={}
    for k,h in zip('ABC','DTU'):
        left,right=np.zeros_like(e),np.zeros_like(e)
        taken=set()
        for i in np.flatnonzero(e.any(1)):
            u=p.close[i,:,1]/p.close[i,:,0]
            j=min(np.flatnonzero(e[i]),key=lambda v:u[v])
            choices={}
            for v in range(len(u)):
                if v==j:
                    continue
                if k=='A' and any(v in g and j in g for g in sectors()):
                    if hot[i,v] and u[v]>=1 and np.isfinite(gain[i,v]):
                        choices[v]=-gain[i,v]
                if k=='B' and weak[i,v] and u[v]<1:
                    choices[v]=abs(u[v]-u[j])
                if k=='C' and hot[i,v] and u[v]>1:
                    choices[v]=abs(np.log(u[j])+np.log(u[v]))
            if not choices:
                continue
            v=min(choices,key=choices.get)
            if (i,j) in taken or (i,v) in taken:
                continue
            left[i,j]=right[i,v]=True
            p.peer[k,i,j],p.peer[h,i,v]=v,j
            taken.update((d,a) for d in range(i,i+5) for a in (v,j))
        confirm(p,sig,k,x,s,left)
        confirm(p,sig,h,x,s,right)
    return dict.fromkeys('ABCDTU',2)


def verify254(p,sig):
    from .verify_orders import plain
    from series04.verify_path import sectors
    import pandas as pd
    y=pd.DataFrame(p.close[:,:,45]).shift(2)
    band=y.rolling(50)
    strong=(y>band.mean()+2*band.std()).values[p.first:]
    sector={j:t for t,g in enumerate(sectors()) for j in g}
    def check(k,d,j,rows):
        year=p.days[d].year
        if k=='D' or year==2015:
            return 1.
        old=[r for r in rows if p.days[r['day']+4].year==year-1]
        if k=='C':
            flags=[r['over_in'] or r['over_out'] for r in old if sector.get(r['j'])==sector.get(j)]
            return float(len(flags)<3 or sum(flags)<len(flags)/2)
        groups=[[],[]]
        for r in old:
            if k=='B' and (r['j']+j)%2==0:
                continue
            idx=r['day'],r['j']
            groups[int(strong[idx])].append(r['x']>=y.values[p.first+idx[0],idx[1]])
        left,right=groups
        if min(len(left),len(right))<3:
            return 1.
        score=sum(right)*len(left)-sum(left)*len(right)
        return float(score==0 or strong[d,j]==(score>0))
    p.training=True
    p.check_weight=check
    return plain(p,sig)


def verify255(p,sig):
    from fractions import Fraction
    from .verify_orders import plain,turnover
    limits={}
    def check(k,d,j,rows):
        count=0
        limits[k,d,j]=None
        for r in reversed(rows):
            if r['j']!=j:
                continue
            if k=='B':
                return .5 if r['over_out'] else 1.
            if k!='A':
                break
            if r['over_out'] or r['over_in']:
                cfg=p.scenario
                t=turnover(p,r['day']+p.first,j,r['buy'],cfg)
                limits[k,d,j]=min(t,Fraction(10**9,17*cfg.participation))
                break
            count+=1
            if count==3:
                break
        return 1.
    def ceiling(k,i,j,cfg,normal):
        if k=='C':
            prices=p.high if cfg.upper else p.low
            a=[prices[v,j,8]*p.volume[v,j,8] for v in range(i-1,i-41,-1)
               if np.isfinite(prices[v,j,8]+p.close[v,j,53])]
            return min(normal,Fraction(str(min(a[:20])))) if len(a)>=20 else 0
        limit=limits[k,i-p.first,j]
        return min(normal,limit) if limit is not None else normal
    p.training=True
    p.check_weight=check
    p.verify_ceiling=ceiling
    return plain(p,sig)


def verify256(p,sig):
    import pandas as pd
    from series03.verify_orders import up
    from series03.verify import block
    from .verify import reserve
    from check_signals import robust
    from series02.verify import old_median
    x,s,n=up(p)
    n=reserve(p,n,5)
    y=pd.DataFrame(p.close[:,:,45])
    o=pd.DataFrame(p.open[:,:,1])
    path=np.log(y/o).rolling(2).sum()
    m=np.log(pd.Series(p.market[:,45,3]/p.market[:,1,0])).rolling(2).sum()
    v=path.sub(m,axis=0).values
    r=np.log(y/o.shift()).values
    mad=robust(r)
    raw=np.isfinite(v)&(mad>0)&(r<0)&(r<old_median(r)-1.5*mad)
    wait=reserve(p,block(p,raw)&np.roll(previous(p),1,0),5)&(2*path.values<r)
    hit=p.close[:,:,1]<p.close[:,:,0]
    morning=np.roll(wait,1,0)&hit
    entries={}
    for k in 'ABCDT':
        kind=np.zeros(n.shape,int)
        for j in range(n.shape[1]):
            i=p.first
            while i<len(n):
                if k!='D' and morning[i,j]:
                    kind[i,j]=2
                    i+=5
                elif k!='T' and n[i,j] and (k!='B' or not wait[i,j]):
                    kind[i,j]=1
                    i+=6
                else:
                    i+=1
        evening=kind==1
        due=np.full(n.shape,224)
        for i,j in zip(*np.where(evening)):
            due[i,j]=278 if hit[i+1,j] else 56
        if k=='C':
            today=(kind==2)&n
            for i,j in zip(*np.where((kind==2)&~n)):
                ids=np.flatnonzero(n[i+1:i+4,j])
                if len(ids):
                    due[i,j]=100+54*ids[0]
        for field,value in [('reference',y.values),('scale',s),('shock',x)]:
            selected=np.where(evening,value,np.roll(value,1,0))
            assert np.allclose(sig[k+field],selected[p.first:],rtol=0,atol=1.e-12,equal_nan=True)
        for field in ('signal','accept'):
            assert np.array_equal(sig[k+field],kind[p.first:]>0)
        assert np.isposinf(sig[k+'target']).all() and (sig[k+'weight']==1).all()
        assert np.array_equal(due[p.first:],sig[k+'anchor'])
        entries[k]=np.where(evening[p.first:],46,2)
    p.quick=46
    p.attempted=lambda k,i,j,o,q,cfg:k=='C' and today[i,j]
    p.variable_fallback=lambda k,slot:k=='C' and slot==2
    return entries


def verify257(p,sig):
    from fractions import Fraction
    from series03.verify_orders import recovery
    from series03.verify import block
    from series02.verify import old_median
    from .verify import reserve
    x,s,e=hits(p)
    a,b,c,t=[np.zeros_like(e) for _ in range(4)]
    first=p.low[:,:,1]*p.volume[:,:,1]
    first[first<=0]=np.nan
    auction=p.low[:,:,0]*p.volume[:,:,0]
    auction[auction<=0]=np.nan
    w=np.log(p.high[:,:,1]/p.low[:,:,1])
    v,m,r=map(old_median,(first,first/auction,w))
    for i,j in zip(*np.where(e)):
        f=p.close[i,:,1]
        o=p.open[i,:,1]
        peers=np.isfinite(f+o)
        peers[j]=False
        start,_,_,end=p.market[i,1]
        broad=peers.sum()>=12 and end>start and f[j]<o[j]
        good=np.isfinite(v[i,j]+m[i,j]+r[i,j]+first[i,j]+auction[i,j])
        lo,hi,close=[Fraction(str(y[i,j,1])) for y in (p.low,p.high,p.close)]
        traded=good and first[i,j]>v[i,j] and hi>lo and 4*close<=3*lo+hi
        a[i,j]=broad or traded
    raw=(s>0)&(x<0)&(x<old_median(x)-1.5*s)
    below=np.zeros_like(e)
    high=np.zeros_like(e)
    for j in range(e.shape[1]):
        last=None
        y=p.close[:,j,45]
        for i in np.flatnonzero(raw[:,j]):
            if last is not None and last>=10 and last>=i-60:
                history=slice(last-10,i+1)
                if np.isfinite(y[history]+p.market[history,45,3]).all():
                    top=y[last-10:last].max()
                    below[i,j]=y[i]<top
                    high[i,j]=y[last:i].max()>=top
            last=i
    hit=p.close[:,:,1]<p.close[:,:,0]
    b=hit&np.roll(reserve(p,block(p,below)&high,5),1,0)
    c=hit&np.roll(reserve(p,recovery(p)[2],5),1,0)
    for k,h,m in zip('ABC','DUV',(a,a|b,a|b|c)):
        dates=reserve(p,m,4)
        confirm(p,sig,k,x,s,dates)
        confirm(p,sig,h,x,s,dates,deadline=62)
    for j in range(e.shape[1]):
        for i in range(p.first+(-7*j)%126,len(e)-4,126):
            t[i,j]=True
    confirm(p,sig,'T',x,s,t)
    return dict.fromkeys('ABCDUVT',2)
