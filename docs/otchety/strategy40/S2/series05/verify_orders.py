"""Reconstruct morning assignments with no calls to the submitted rules."""
from fractions import Fraction
from statistics import median
import numpy as np
from audit import integer,amount
from .verify_loss import hits,confirm


def turnover(p,i,j,k,cfg):
    t=(p.high if cfg.upper else p.low)
    prior=[t[d,j,k]*p.volume[d,j,k] for d in range(i-40,i)
           if np.isfinite(t[d,j,k]+p.close[d,j,-1])]
    return Fraction(str(median(prior[-20:]))) if len(prior)>=20 else 0


def verify242(p,sig):
    x,s,e=hits(p)
    for k in 'ABCDUVW':
        confirm(p,sig,k,x,s,e)

    def verify_ceiling(key,i,j,cfg,normal):
        if key not in 'CW':
            return normal
        return min(turnover(p,i,j,k,cfg) for k in (2+cfg.delay,4+2*cfg.delay))

    def retry_slots(key,b,entries,cfg):
        projected=entries.copy()
        k=2+cfg.delay
        for row in b:
            d,j=int(row['day']),int(row['j'])
            i=d+p.first
            if key=='D' or row['status']=='no_budget':
                assert not any(row[v] for v in ('posted','frozen','retry','reposted','primary','reason'))
                continue
            assert row['primary']==k
            level=(p.low if key in ['B','V'] else p.close)[i,j,1]
            o,low=p.open[i,j,k],p.low[i,j,k]
            assert level==row['passive']
            reason=('sub_lot' if row['posted']==0 else 'no_open' if not np.isfinite(o)
                    else 'no_fill' if low>=level else 'uncertain' if key in 'UVW' and o>=level else '')
            assert row['reason']==reason
            expired=reason in ['no_fill','uncertain']
            assert row['cancel_after']==k*expired and row['cancelled']==(k+1)*expired
            repeat=reason=='no_fill' and key in ['C','W']
            if repeat:
                projected[d,j]=k+2
                assert row['retry']==4+2*cfg.delay and row['buy']>row['cancelled']
            else:
                assert row['retry']==row['reposted']==0
        return projected

    def submitted(row,key,i,j,k,money,lot,cfg):
        limit=Fraction(str(row['passive']))
        q=money//(limit*lot)*lot
        assert row['frozen']==integer(money)==row['limit'] and q==row['posted']
        if row['retry']:
            protect=limit*201/200
            qty=money//(protect*lot*(10000+cfg.bp)/10000)*lot
            assert row['reposted']==qty
            o=p.open[i,j,k]
            why=('sub_lot' if not qty else 'no_open' if not np.isfinite(o)
                 else 'guard' if Fraction(str(o))>protect else None)
            if why:
                assert row['status']==why
                return None
            assert row['route']=='market'
            return o,qty
        if row['reason']:
            assert row['status']==row['reason']
            return None
        assert row['route']=='limit' and k==row['primary']
        return row['passive'],q

    p.verify_ceiling=verify_ceiling
    p.retry_slots=retry_slots
    p.submitted=submitted
    return {k:np.full(e[p.first:].shape,2) for k in 'ABCDUVW'}


def verify243(p,sig):
    x,s,e=hits(p)
    for k in 'ABCD':
        confirm(p,sig,k,x,s,e)

    def verify_ceiling(key,i,j,cfg,normal):
        if key=='A':
            return min(normal,turnover(p,i,j,46,cfg))
        if key=='D':
            return normal
        slot=8 if key=='B' else 2+cfg.delay
        levels=p.high if cfg.upper else p.low
        values=[]
        for t in range(i-1,i-41,-1):
            if np.isfinite(levels[t,j,slot]+p.close[t,j,-1]):
                values.append(levels[t,j,slot]*p.volume[t,j,slot])
                if len(values)==20:
                    break
        if len(values)<20:
            return 0
        if key=='C':
            return min(normal,Fraction(str(min(values[:5]))))
        a,b,c,d=[median(values[h:h+5]) for h in range(0,20,5)]
        return min(normal,Fraction(str(a))) if a<b<c<d else normal
    p.verify_ceiling=verify_ceiling
    return dict.fromkeys('ABCD',2)


def verify244(p,sig):
    from check_signals import robust
    from book import SCENARIOS
    from series04.verify_path import sectors
    x,s,e=hits(p)
    a,b,c=[np.zeros_like(e) for _ in range(3)]
    y=p.close[:,:,45]
    r=np.log(p.close[:,:,1]/p.close[:,:,0])
    sd=robust(r)
    for i in np.flatnonzero(e.any(1)):
        candidates=np.flatnonzero(e[i])
        gain=y[i-2]/y[i-22]-1
        scores={}
        for j in candidates:
            h=np.nan
            for group in sectors():
                if j in group:
                    h=gain[j]-sum(gain[t] for t in group if j!=t)/(len(group)-1)
            diff=x[i-1,j]/s[i-1,j]-r[i,j]/sd[i,j] if sd[i,j]>0 else np.nan
            amount=turnover(p,i,j,2,SCENARIOS['base'])
            pressure=-min(1e7/17,float(amount)/10)/(p.low[i,j,1]*p.volume[i,j,1]) if amount else np.nan
            scores[j]=[v if np.isfinite(v) else -np.inf for v in (h,diff,pressure)]
        for h,out in enumerate((a,b,c)):
            out[i,max(candidates,key=lambda j:scores[j][h])]=True
    for k,m in zip('ABCD',(a,b,c,e)):
        confirm(p,sig,k,x,s,e,m)
    return dict.fromkeys('ABCD',2)


def plain(p,sig,keys='ABCD'):
    x,s,e=hits(p)
    for k in keys:
        confirm(p,sig,k,x,s,e)
    return dict.fromkeys(keys,2)


def verify245(p,sig):
    x,s,e=hits(p)
    for k in 'ABCD':
        confirm(p,sig,k,x,s,e,deadline=62 if k=='B' else 224)
    def attempted(k,i,j,o,q,cfg):
        return k=='A' or k=='C' and p.close[i,j,0]<=p.close[i,j,50]
    def expected(k,i,j,o,q,pay,cfg,limit):
        if k!='C' or attempted(k,i,j,o,q,cfg):
            return limit
        days=np.flatnonzero(p.close[i+1:i+4,j,45]>=p.close[i,j,0])
        return limit if not len(days) else int(days[0]+1)*54+46
    p.attempted=attempted
    p.expected=expected
    p.exit_fallback=True
    return dict.fromkeys('ABCD',2)


def verify246(p,sig):
    x,s,e=hits(p)
    quick={k:set() for k in 'ABCD'}
    for k in 'ABC':
        due=np.full(e.shape,224)
        for i,j in zip(*np.where(e)):
            g,f=p.close[i,j,:2]
            prev=p.close[i-2,j,45]
            threshold=sum(map(lambda v:Fraction(str(v)),[g,f,prev,-p.close[i-1,j,45]]))/2
            for stamp in [7,55,99,109,153,163,207]:
                h,t=divmod(stamp,54)
                y=p.close[i+h,j,t]
                if not np.isfinite(y):
                    continue
                reached=(y>=g if k=='A' else y/p.market[i+h,t,3]>=prev/p.market[i-2,45,3]
                         if k=='B' else Fraction(str(y))>=threshold)
                if reached:
                    if h:
                        due[i,j]=stamp+1
                    else:
                        quick[k].add((i,j))
                    break
        confirm(p,sig,k,x,s,e,deadline=due[p.first:])
    confirm(p,sig,'D',x,s,e)
    p.attempted=lambda k,i,j,o,q,cfg:(i,j) in quick[k]
    p.quick=8
    def expected(k,i,j,o,q,pay,cfg,limit):
        h,t=divmod(limit,54)
        if limit<224 and not np.isfinite(p.open[i+h,j,t+cfg.delay:53]).any():
            return 224
        return limit
    p.expected=expected
    return dict.fromkeys('ABCD',2)


def scheduled(p,sig,deadlines):
    x,s,e=hits(p)
    for k,v in deadlines.items():
        confirm(p,sig,k,x,s,e,deadline=v[p.first:])
    confirm(p,sig,'D',x,s,e)
    def expected(k,i,j,o,q,cost,cfg,limit):
        h,t=divmod(limit,54)
        if limit<224 and not np.isfinite(p.open[i+h,j,t+cfg.delay:53]).any():
            return 224
        return limit
    p.expected=expected
    return dict.fromkeys('ABCD',2)


def verify247(p,sig):
    from series04.verify_path import sectors
    _,_,e=hits(p)
    due={k:np.full(e.shape,224) for k in 'ABC'}
    for i,j in zip(*np.where(e)):
        prior=[]
        for t in [i,i+1,i+2]:
            last=next(v for v in p.close[t,j,::-1] if np.isfinite(v))
            prior.append(last)
        hit=np.flatnonzero(p.close[i+1:i+4,j,0]<prior)
        if not len(hit):
            continue
        h=int(hit[0])+1
        due['A'][i,j]=54*h+1
        if not p.close[i+h,j,1]>=prior[h-1]:
            due['B'][i,j]=54*h+2
        names=next(([v for v in group if v!=j] for group in sectors() if j in group),[])
        v=p.close[i+h,:,1]/p.close[i-2,:,45]
        if not names or not v[j]>=sum(v[names])/len(names):
            due['C'][i,j]=54*h+2
    return scheduled(p,sig,due)


def verify248(p,sig):
    def attempted(k,i,j,o,q,cfg):
        end=p.close[i,j,50]
        if np.isnan(end):
            return False
        if k=='C':
            return not p.low[i,j,1]<=end<=p.high[i,j,1]
        earlier=p.close[i,j,44]
        if np.isnan(earlier):
            return False
        return k=='A' and end<min(o,earlier) or k=='B' and earlier>o and p.market[i,44,3]>p.market[i,50,3]
    p.attempted=attempted
    return plain(p,sig)


def verify249(p,sig):
    from .verify_trim249 import replay
    p.special_replay=replay
    return plain(p,sig)


def verify250(p,sig):
    from series04.verify_path import sectors
    def check(k,d,j,rows):
        if k=='D':
            return 1.
        old={}
        for r in reversed(rows):
            if not r['q']:
                continue
            t=r['day']
            if k=='C':
                if r['j']==j and 1<=d-t-4<=20:
                    return float(r['net']>=0)
                continue
            if d-t>4:
                break
            name=r['j']
            i=p.first+d
            f=p.close[i,name,1]
            if np.isnan(f):
                f=next(a for a in p.close[i-1,name,::-1] if np.isfinite(a))
            qty=int(r['q'])
            a=amount(r['o'],qty,p.scenario.bp)
            net=integer(amount(f,qty,0))-integer(a)-integer(a/2000)
            if k=='A' and net<0 and any(j in g and name in g for g in sectors()):
                return .5
            old.setdefault(t,[]).append(net)
        if k=='B' and any(len(v)>1 and sum(v)<0 for v in old.values()):
            return 0.
        return 1.
    p.check_weight=check
    return plain(p,sig)


def verify251(p,sig):
    from series03.verify_orders import up
    x,s,n=up(p)
    hit=p.close[:,:,0]>p.close[:,:,1]
    y=p.close[:,:,45]
    for k in 'ABCD':
        due=np.full(n.shape,224)
        e=np.zeros_like(n)
        for j in range(n.shape[1]):
            t=p.first
            while t+5<len(n):
                if not n[t,j]:
                    t+=1
                    continue
                d=t+1
                e[d,j]=hit[d,j]
                if hit[d,j] and y[d,j]>=p.close[d,j,0]:
                    due[d,j]=62
                    if k=='C':
                        again=np.flatnonzero(hit[d+2:d+4,j])
                        if len(again):
                            z=d+2+again[0]
                            e[z,j]=True
                            due[z,j]=116 if z==d+2 else 62
                    if k in 'AB':
                        t=d+2
                        if k=='A':
                            while t<d+5 and not any(y[h,j]>=y[d-2,j] for h in range(d+1,t)):
                                t+=1
                        continue
                t+=6
        confirm(p,sig,k,x,s,e,deadline=due[p.first:])
    return dict.fromkeys('ABCD',2)
