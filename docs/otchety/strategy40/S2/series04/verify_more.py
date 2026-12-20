"""Verification of later holding rules, separate from execution code."""
import numpy as np
from series03.verify import check
from .verify import reserve,weekly


def verify199(p,sig):
    z,s,u=next(weekly(p))
    e=reserve(p,u,5)
    y=p.close[:,:,45]
    a=e.copy()
    for i,j in zip(*np.where(e)):
        a[i,j]=not (p.open[i,j,1]<=.98*y[i-1,j] and y[i,j]>=p.open[i,j,1])
        due=278
        for h in range(1,6):
            v=p.close[i+h-1,j]
            last=v[np.isfinite(v)][-1]
            if p.open[i+h,j,1]<=last*.98:
                due=h*54+2
                break
        assert sig['Banchor'][i-p.first,j]==due
    for k in 'ABD':
        check(p,sig,k,z,s,e,a if k=='A' else e)
        if k!='B':
            assert np.all(sig[k+'anchor']==278)
    c=np.roll(e,1,axis=0)
    check(p,sig,'C',np.roll(z,1,0),np.roll(s,1,0),c,c&(y<np.roll(y,1,0)))
    assert np.all(sig['Canchor']==224)
    assert all(np.all(sig[k+'weight']==1) for k in 'ABCD')
    return {k:46 for k in 'ABCD'}


def verify200(p,sig):
    z,s,u=next(weekly(p))
    e=reserve(p,u,5)
    a,b=e.copy(),e.copy()
    for i,j in zip(*np.where(e)):
        obs=np.isfinite(p.close[i-5:i,j,1:53])
        a[i,j]=np.isfinite(p.close[i-5:i+1,j,45]).all()
        b[i,j]=obs.all() or (obs[-1].all() and np.isfinite(p.close[i,j,1:46]).all())
        h=next((t for t in range(1,5) if not np.isfinite(p.close[i+t,j,45])),5)
        assert sig['Canchor'][i-p.first,j]==54*h+(8 if h==5 else 46)
    for k,m in zip('ABCD',(a,b,e,e)):
        check(p,sig,k,z,s,e,m)
        assert np.all(sig[k+'weight']==1)
        if k!='C':
            assert np.all(sig[k+'anchor']==278)
    p.allow_next=True
    return {k:46 for k in 'ABCD'}


def verify201(p,sig):
    from .verify_path import extended
    from .verify_trim import replay
    extended(p,sig)
    for k in 'ABCD':
        assert np.all(sig[k+'anchor']==278)
    p.special_replay=replay
    return {k:46 for k in 'ABCD'}


def verify202(p,sig):
    import pandas as pd
    from series03.verify_orders import up
    z,s,e=up(p)
    y=p.close[:,:,45]
    mean=pd.DataFrame(y).shift().rolling(50).mean().values
    v=np.log(pd.DataFrame(y).div(p.market[:,45,3],axis=0))
    mid=v.shift().rolling(20).mean().values
    v=v.values
    for k in 'ABCD':
        u=np.zeros_like(e)
        free=np.ones(e.shape[1],bool)
        end=np.full(e.shape[1],-1)
        old=np.full(e.shape[1],np.nan)
        for t in range(p.first,len(y)-5):
            if k=='A':
                free|=(t-1>=end)&(y[t-1]>=old)
            if k=='C':
                free|=(t-1>end)&(y[t-2]<=mean[t-1])
            for j in np.flatnonzero(e[t]&free&(end<t)):
                u[t,j]=True
                deadline=56
                if p.close[t+1,j,1]<p.close[t+1,j,0]:
                    level=mid[t,j]
                    hit=[a for a in range(1,5) if v[t,j]<level<=v[t+a,j]]
                    deadline=min(hit)*54+46 if hit else 278
                assert sig[k+'anchor'][t-p.first,j]==deadline
                end[j]=t+(5 if k=='D' else deadline//54)
                old[j]=y[t-1,j]
                free[j]=k in 'BD'
        check(p,sig,k,z,s,u)
        assert np.all(sig[k+'weight']==1)
    return {k:46 for k in 'ABCD'}


def verify203(p,sig):
    from series03.verify_orders import recovery
    z,s,h,_=recovery(p)
    w,r=[a[2] for a in list(weekly(p))[:2]]
    e=reserve(p,h|w|r,5)
    masks={k:np.zeros_like(e) for k in 'ABCD'}
    for t in range(p.first,len(e)):
        a=np.flatnonzero(e[t]&h[t])
        b=np.flatnonzero(e[t]&(w[t]|r[t]))
        for j in np.flatnonzero(e[t]):
            masks['A'][t,j]=len(a)==0 or j in a
            masks['B'][t,j]=len(b)==0 or j in b
            masks['C'][t,j]=w[t,j] and r[t,j]
            masks['D'][t,j]=True
            for k in masks:
                short=(k in 'AD' and j in a) or (k=='B' and j not in b)
                assert sig[k+'anchor'][t-p.first,j]==(62 if short else 278)
    for k,m in masks.items():
        check(p,sig,k,z,s,e,m)
        assert np.all(sig[k+'weight']==1)
    return {k:46 for k in 'ABCD'}


def prior_positions(rows,d):
    return [r for r in rows if r['day']<d and r['q']>0
            and 54*(d-int(r['day']))+45<int(r['sell'])]


def fixed_week(p,sig):
    z,s,u=next(weekly(p))
    e=reserve(p,u,5)
    for k in 'ABCD':
        check(p,sig,k,z,s,e)
        assert np.all(sig[k+'weight']==1) and np.all(sig[k+'anchor']==278)
    return u,e


def verify204(p,sig):
    from .verify_path import sectors
    u,e=fixed_week(p,sig)
    def weight(k,d,j,rows):
        if k=='A':
            i=d+p.first
            names=sorted(np.flatnonzero(e[i]),key=lambda h:u[i-120:i,h].sum())
            return float(j in names[:2])
        if k=='D':
            return 1.
        old=prior_positions(rows,d)
        if k=='B':
            g=next((v for v in sectors() if j in v),[])
            return .5 if any(r['j'] in g for r in old) else 1.
        return float(all(e[p.first+r['day']].sum()<3 for r in old))
    p.check_weight=weight
    return {k:46 for k in 'ABCD'}


def verify205(p,sig):
    from audit import amount,integer
    fixed_week(p,sig)
    def weight(k,d,j,rows):
        if k=='D':
            return 1.
        cfg=p.scenario
        rows=rows[rows['q']>0]
        if k=='C':
            for t in range(d-1,-1,-1):
                old=rows[(rows['day']<=t)&(rows['day']+5>=t)]
                if not len(old):
                    return 1.
                v=0
                for r in old:
                    a=t-int(r['day'])
                    if a==0:
                        day=int(r['day'])+p.first
                        last=p.close[day,r['j']]
                        close=last[np.isfinite(last)][-1]
                        cost=amount(r['o'],int(r['q']),cfg.bp)
                        v+=integer(amount(close,int(r['q']),0))-integer(cost)-integer(cost/2000)
                    else:
                        v+=r['future_net'][a-1]
                if v:
                    return float(v>0)
            return 1.
        a=rows['day']+5<d
        current=rows[~a]
        if k=='B':
            balance=17*cfg.reserve+rows['net'][a].sum()
            for r in current:
                v=amount(r['o'],int(r['q']),cfg.bp)
                balance-=integer(v)+integer(v/2000)
            return float(balance>=cfg.reserve)
        gain=0
        for r in current:
            if r['day']+5==d and r['sell']%54<46:
                continue
            t=p.first+d
            h=r['j']
            latest=p.close[t,h,:46]
            if not np.isfinite(latest).any():
                latest=p.close[:t,h].ravel()
            v=amount(r['o'],int(r['q']),cfg.bp)
            gain+=integer(amount(latest[np.isfinite(latest)][-1],int(r['q']),0))-integer(v)-integer(v/2000)
        return .5 if gain<0 else 1.
    p.check_weight=weight
    return {k:46 for k in 'ABCD'}


def verify206(p,sig):
    z,s,u=next(weekly(p))
    e=reserve(p,u,5)
    masks=[np.zeros_like(e) for _ in range(3)]
    y=p.close[:,:,45]
    for i,j in zip(*np.where(e)):
        w=y[i-2:i+1]
        valid=np.isfinite(w).all(0)
        if not valid[j] or valid.sum()<13:
            continue
        a,b=np.log(w[1:]/w[:-1])
        half=valid.sum()/2
        broad=(a[valid]<0).sum()>half
        masks[0][i,j]=b[j]<0 and (b[valid]<0).sum()<half and (b[valid]>0).sum()>(a[valid]>0).sum()
        masks[1][i,j]=broad and (b[valid]<0).sum()>half and np.ptp(b[valid])<np.ptp(a[valid])
        masks[2][i,j]=broad and a[j]>=0 and b[j]<0
    from .verify import fixed_filters
    return fixed_filters(p,sig,z,s,e,masks)


def capacity(p,slot,i,j):
    from statistics import median
    a=[p.low[t,j,slot]*p.volume[t,j,slot] for t in range(i-40,i)
       if np.isfinite(p.close[t,j,-1]+p.low[t,j,slot])]
    return median(a[-20:])/10 if len(a)>=20 else np.nan


def verify207(p,sig):
    from series03.verify_orders import up
    z,s,u=up(p)
    e=reserve(p,u,5)
    a,b,c,f=[np.zeros_like(e) for _ in range(4)]
    for i,j in zip(*np.where(e)):
        v=[capacity(p,k,i,j) for k in (46,8,45,47,7,9)]
        a[i,j]=v[0]>=1e7/17 and v[1]>=1e7/17
        b[i,j]=np.isfinite(v).all()
        w=min(v)/v[0] if b[i,j] else 0
        assert sig['Bweight'][i-p.first,j]==w
        for t in range(i,i+3):
            ok=capacity(p,46,t,j)>=1e7/17
            if ok:
                break
        f[t,j]=True
        c[t,j]=ok
        assert sig['Canchor'][t-p.first,j]==54*(i+5-t)+8
    for k,m in zip('ABCD',(a,b,c,e)):
        check(p,sig,k,z,s,f if k=='C' else e,m)
        if k!='B':
            assert np.all(sig[k+'weight']==1)
        if k!='C':
            assert np.all(sig[k+'anchor']==278)
    return {k:46 for k in 'ABCD'}


def verify208(p,sig):
    from fractions import Fraction
    from statistics import median
    from audit import amount
    from .verify_path import verify197
    from series03.verify_orders import up
    entry=verify197(p,sig)
    del p.attempted
    z,s,u=up(p)
    check(p,sig,'U',z,s,reserve(p,u,5))
    assert np.array_equal(sig['Uanchor'],sig['Banchor']) and np.all(sig['Uweight']==1)
    def submitted(row,key,i,j,k,money,lot,cfg):
        e=p.close[i,j,45]
        assert k>45
        lim=key in 'BU'
        px=amount(e,lot,0) if lim else amount(e,lot,cfg.bp)*Fraction(201,200)
        q=(money//px)*lot
        if key=='C':
            for slot in (2,8):
                v=[p.volume[t,j,slot] for t in range(i-40,i)
                   if np.isfinite(p.close[t,j,-1]+p.volume[t,j,slot])]
                if len(v)<20:
                    assert row['status']=='no_budget'
                    return None
                shares=Fraction(str(median(v[-20:])))*cfg.participation*cfg.fraction/10000
                q=min(q,shares//lot*lot)
        assert row['posted']==q
        o=p.open[i,j,k]
        why=None
        if not q:
            why='sub_lot'
        elif not np.isfinite(o):
            why='no_open'
        elif lim and not (p.low[i,j,k]<e and (key!='U' or o<e)):
            why='no_fill'
        elif not lim and Fraction(str(o))>Fraction(str(e))*Fraction(201,200):
            why='guard'
        if why:
            assert row['status']==why
            return None
        assert row['route']==('limit' if lim else 'market')
        return (e if lim else o),q
    p.submitted=submitted
    return dict(entry,U=46)


def verify209(p,sig):
    from .verify import source184
    z,s,e,_=source184(p)
    for k in 'AD':
        check(p,sig,k,z,s,e)
        assert np.all(sig[k+'weight']==1) and np.all(sig[k+'anchor']==278)
    from .verify_path import check_delay
    for k in 'BCU':
        check_delay(p,sig,k,z,s,e)
    return dict(A=47,B=1,C=2,D=46,U=8)


def verify210(p,sig):
    from .verify import source184
    z,s,u,_=source184(p)
    y=p.close[:,:,45]
    e=np.roll(u,1,0)
    for k in 'ABCD':
        for name,val in [('reference',y),('scale',s),('shock',z)]:
            assert np.allclose(sig[k+name],val[p.first-1:-1],atol=1.e-12,rtol=0,equal_nan=True)
        for name in ('signal','accept'):
            assert np.array_equal(sig[k+name],e[p.first:])
        assert np.all(sig[k+'weight']==1) and np.isposinf(sig[k+'target']).all()
    for t,j in zip(*np.where(u)):
        h=next((v for v in range(1,5) if y[t+v,j]>y[t,j]),0)
        stamps=[54*h+1 if h else 224,241,54*(h-1)+46 if h>1 else 224,224]
        for k,r in zip('ABCD',stamps):
            assert sig[k+'anchor'][t+1-p.first,j]==r
    p.attempted=lambda k,i,j,o,q,cfg:k=='C' and y[i,j]>y[i-1,j]
    p.quick=46
    p.exit_fallback=True
    return {k:2 for k in 'ABCD'}
