"""Reconcile quantity restrictions against independent historical observations."""
from fractions import Fraction
from statistics import median
import numpy as np
from .verify_day import clock_rows,ordinary,observations


def base(p,sig):
    def generate():
        for h,z,sc,masks in clock_rows(p):
            yield h,z,sc['A'],[masks[0]]*4
    return ordinary(p,sig,generate())


def verify287(p,sig):
    entry=base(p,sig)
    old=np.zeros(p.close.shape[:2],int)
    for t,y,scale,hit in observations(p):
        old[hit&(old==0)]=t+3
    def ceiling(k,i,j,cfg,normal):
        if k=='D' or not normal:
            return normal
        def value(t,h):
            px=p.high if cfg.upper else p.low
            return px[t,j,h]*p.volume[t,j,h]
        if k=='C':
            end=entry[k][i-p.first,j]
            return normal if all(sum(value(i,u) for u in range(h-3,h))>=3*float(normal)
                                 for h in (end,end-3)) else 0
        n=20 if k=='A' else 5
        v=[]
        for t in range(i-1,i-1-(40 if k=='A' else 120),-1):
            if k=='B' and not old[t,j]:
                continue
            h=8 if k=='A' else old[t,j]+cfg.delay
            if np.isfinite(p.close[t,j,-1]+p.open[t,j,h]):
                v.append(value(t,h))
                if len(v)==n:
                    threshold=median(v) if k=='A' else sorted(v)[1]
                    return min(normal,Fraction(str(threshold)))
        return 0 if k=='A' else normal
    p.verify_ceiling=ceiling
    return entry


def verify288(p,sig):
    entry=base(p,sig)
    def submitted(row,key,i,j,k,money,lot,cfg):
        a=entry[key][i-p.first,j]-3
        assert a+3+cfg.delay==k
        y=p.close[i,j,a+2]
        price=Fraction(str(y))
        if key=='B':
            price=Fraction(str(max(p.high[i,j,h] for h in range(a,a+3))))
        elif key=='A' or p.close[i,j,a-1]>=p.open[i,j,a-3] or p.close[i,j,a-1]<=y:
            price*=Fraction(201,200)
        q=(money//(lot*price*Fraction(10000+cfg.bp,10000)))*lot
        assert float(price)==row['guard'] and q==row['posted']
        o=p.open[i,j,k]
        reason=('sub_lot' if not q else 'no_open' if not np.isfinite(o)
                else 'guard' if Fraction(str(o))>price else '')
        if reason:
            assert row['status']==reason
            return None
        assert row['route']=='market'
        return o,q
    p.submitted=submitted
    previous=p.proof
    def proof(key,book,report):
        previous(key,book,report)
        a=book if key=='D' else book[book['status']=='no_budget']
        assert not a['posted'].any() and not a['guard'].any()
    p.proof=proof
    return entry


def verify289(p,sig):
    from .verify_later import neighbors
    from .verify_day import filtered
    from series04.verify import reserve
    groups=neighbors()
    history=list(clock_rows(p))
    raw=np.logical_or.reduce([v[3][0] for v in history])
    free=reserve(p,raw,4)
    blocked=np.zeros(len(raw),bool)
    used=np.zeros_like(raw)
    def generate():
        for h,z,sc,masks in history:
            d=masks[0]
            eligible=free&d
            free[eligible]=False
            if (h-7)%6==0:
                blocked[:]=False
            a,b,c=[np.zeros_like(d) for _ in range(3)]
            for i in np.flatnonzero(eligible.any(1)):
                names=np.flatnonzero(eligible[i])
                def score(j):
                    old=[p.low[u,j,h+3]*p.volume[u,j,h+3] for u in range(i-40,i)
                         if p.present[u,j,h+3] and p.present[u,j,53]]
                    return median(old[-20:]) if len(old)>=20 else -1.
                if not blocked[i]:
                    a[i,min(names,key=lambda j:z[i,j]/sc['A'][i,j])]=True
                    b[i,max(names,key=score)]=True
                    blocked[i]=True
                for j in names:
                    if not used[i,j]:
                        c[i,j]=True
                        used[i,[j,*groups.get(j,[])]]=True
            yield h,z,sc['A'],(a,b,c,d)
    return filtered(p,sig,generate())


def verify290(p,sig):
    from series05.verify_loss import previous
    from series02.verify import old_median
    from .verify_later import neighbors
    names=neighbors()
    strong=previous(p)
    hours=list(clock_rows(p))
    sectors={k:np.zeros((12,*strong.shape),bool) for k in 'CU'}
    booked=set()
    p.peer={}
    for i in range(p.first,len(strong)-4):
        shocks=[(h,z[i,j]/sc['A'][i,j],j) for h,(_,z,sc,masks) in enumerate(hours)
                for j in names if masks[0][i,j]]
        if not shocks:
            continue
        t,_,j=min(shocks)
        quotes=hours[t][1][i]
        candidates=sorted((quotes[k],k) for k in names[j] if quotes[k]>=0)
        if not candidates:
            continue
        v=candidates[0][1]
        if (i,j) in booked or (i,v) in booked:
            continue
        for label,target,other in [('C',j,v),('U',v,j)]:
            p.peer[label,i,target]=other
            sectors[label][t,i,target]=True
            booked.update((h,target) for h in range(i,i+5))
    def generate():
        for t,(a,z,sc,masks) in enumerate(hours):
            reg=np.zeros_like(strong)
            for j in range(17):
                first=p.first+(26*t-3*j)%312
                reg[first::312,j]=True
            w=(p.low[:,:,a:a+3]*p.volume[:,:,a:a+3]).sum(2)
            hot=w>2*old_median(w)
            valid=np.isfinite(p.close[:,:,a-6:a]).all(2)&(sc['B']>0)&(sc['A']>0)
            up=strong&valid&(z>0)&(z>old_median(z)+3*sc['A'])
            yield a,z,sc['A'],(masks[0],masks[0]&hot,sectors['C'][t],reg,up&hot,sectors['U'][t])
    entry=ordinary(p,sig,generate(),keys='ABCDTU')
    for k in 'ABDT':
        for d,j in zip(*np.where(sig[k+'signal'])):
            p.peer[k,d+p.first,j]=j
    previous_proof=p.proof
    cache={}
    def proof(key,book,report):
        previous_proof(key,book,report)
        for r in book:
            d,j=int(r['day']),int(r['j'])
            assert r['pair_id']==(d+1 if key in 'CU' else 0)
            assert r['mate']==(p.peer[key,d+p.first,j] if key in 'CU' else -1)
        cache[key]=(book,report)
        if len(cache)<6:
            return
        def value(r):
            i=r['day']+p.first
            index=p.market[i+4,r['sell']%54,0]/p.market[i,r['buy'],0]-1
            return r['net']-index*r['debit']
        total=np.zeros(2)
        count=np.zeros(2,int)
        assert len(cache['C'][0])==len(cache['U'][0])
        for x,y in zip(cache['C'][0],cache['U'][0]):
            assert x['limit']==y['limit'] and x['day']==y['day']
            if min(x['q'],y['q'])<=0:
                continue
            v=value(x)/x['debit']-value(y)/y['debit']
            if np.isfinite(v):
                t=int(x['day']>=p.split)
                count[t]+=1
                total[t]+=v*min(x['debit'],y['debit'])/100
        assert list(count)==cache['C'][1]['matches']
        assert np.allclose(total,cache['C'][1]['matched'],atol=1.e-6,rtol=0)
        slots={}
        for k in 'AD':
            for r in cache[k][0]:
                if r['q']>0 and np.isfinite(value(r)):
                    ix=k,r['buy'],int(r['day']>=p.split)
                    slots.setdefault(ix,np.zeros(2))[:]+=[value(r),r['debit']]
        result=np.zeros(2)
        for t in (0,1):
            for h in range(54):
                (a,u),(d,v)=[slots.get((k,h,t),(0,0)) for k in 'AD']
                if u*v>0:
                    result[t]+=min(u,v)*(a/u-d/v)/100
        assert np.allclose(result,cache['A'][1]['balanced'],atol=1.e-6,rtol=0)
        cache.clear()
    p.proof=proof
    return entry


def verify291(p,sig):
    from .verify_later import neighbors
    entry=base(p,sig)
    groups=neighbors()
    def sector(j):
        return min(j,*groups[j]) if j in groups else -1
    years=p.days.year.to_numpy()
    months=p.days.month.to_numpy()
    cache={}
    details={}
    def decision(k,d,j,prior):
        year=years[d]
        if year==2015 or k=='D':
            return 1,0,0
        slot=entry[k][d,j]
        flag=(p.scenario,k,year,slot if k=='B' else sector(j))
        if flag in cache:
            return cache[flag]
        rows=[r for r in prior if years[r['day']+4]==year-1]
        if k=='B':
            near=[r for r in rows if r['buy']-p.scenario.delay in (slot-3,slot+3)]
            count=sum(bool(r['over_in'] or r['over_out']) for r in near)
            result=int(len(near)<10 or count*3<len(near)),0,len(near)
        elif k=='A':
            hits=[r['x']>=sig['Dreference'][r['day'],r['j']] for r in rows if sector(r['j'])!=sector(j)]
            result=1,int(len(hits)>=20 and sum(hits)<len(hits)/2),len(hits)
        else:
            values={}
            n=0
            for r in rows:
                if sector(r['j'])==sector(j):
                    m=months[r['day']+4]
                    values[m]=values.get(m,0)+int(r['net'])
                    n+=1
            if values:
                del values[max(sorted(values),key=values.get)]
            result=int(n<10 or sum(values.values())>0),0,n
        cache[flag]=result
        return result
    def check(k,d,j,rows):
        details[k,d,j]=decision(k,d,j,rows)
        return details[k,d,j][0]
    def expected(k,i,j,o,q,paid,cfg,limit):
        return 62 if details[k,i-p.first,j][1] else 224
    prior=p.proof
    def proof(key,book,report):
        prior(key,book,report)
        for r in book:
            model=details[key,r['day'],r['j']]
            assert model==(r['effective'],r['short'],r['training'])
    p.proof=proof
    p.training=True
    p.expected,p.check_weight=expected,check
    return entry
