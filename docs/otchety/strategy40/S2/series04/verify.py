"""Fractional cash replay independent of longbook. Verify prices and each mark."""
import json
from fractions import Fraction
from statistics import median
import numpy as np
from audit import integer,amount,check_metrics,sampling
from k12dev import TEMP,sha,write,M,NAMES
from book import SCENARIOS
from series02.reference import read
from series03.verify_orders import recovery
from series03.verify import check
from rules65 import read as payouts


def reserve(p,e,h):
    ok=np.zeros_like(e)
    for j in range(e.shape[1]):
        first=p.first
        for d in np.flatnonzero(e[:-h,j]):
            if d>=first:
                ok[d,j]=True
                first=d+h+1
    return ok


def verify178(p,sig):
    z,s,u,_=recovery(p)
    e=reserve(p,u,5)
    v=np.log(p.close[:,:,45]/p.market[:,45,3,None])
    for k in 'ABCD':
        check(p,sig,k,z,s,e)
        assert np.all(sig[k+'weight']==1)
    for i,j in zip(*np.where(e)):
        target=(v[i-50:i,j].mean()+v[i,j])/2
        w=v[i:i+5,j]
        dates=[5*54+8,next((54*a+46 for a in range(1,5) if w[a]>=target),278),
               next((54*a+46 for a in range(1,5) if w[a]<=w[a-1]),278),62]
        for k,r in zip('ABCD',dates):
            assert sig[k+'anchor'][i-p.first,j]==r
    return {k:46 for k in 'ABCD'}


def exact(row,funds,p,cfg,sig,key,k,size=None):
    d,j=int(row['day']),int(row['j'])
    i=d+p.first
    assert row['buy']==k
    if not sig[key+'accept'][d,j] or size==0:
        assert row['status']=='filter'
        return None
    lot=int(np.gcd.reduce(p.daily[i-20:i,j]))*cfg.multiple
    if min(p.daily[i-20:i,j])==0:
        lot=0
    assert row['lot']==lot
    x=p.high if cfg.upper else p.low
    prev=[x[t,j,k]*p.volume[t,j,k] for t in range(i-40,i)
          if np.isfinite(x[t,j,k]) and np.isfinite(p.close[t,j,-1])]
    cap=Fraction(str(median(prev[-20:]))) if len(prev)>=20 else 0
    if hasattr(p,'peer'):
        v=p.peer[key,i,j]
        second=[x[t,v,k]*p.volume[t,v,k] for t in range(i-40,i)
                if np.isfinite(x[t,v,k]+p.close[t,v,-1])]
        cap=min(cap,Fraction(str(median(second[-20:])))) if len(second)>=20 else 0
    if hasattr(p,'verify_ceiling'):
        cap=p.verify_ceiling(key,i,j,cfg,cap)
    money=min(Fraction(max(0,funds-2)*20,2001),cap*cfg.participation/100 if cap else 0)
    weight=sig[key+'weight'][d,j] if size is None else size
    money=money*Fraction(str(weight))*cfg.fraction/100
    assert row['limit']==integer(money)
    if not lot or not money:
        assert row['status']=='no_budget'
        return None
    if hasattr(p,'submitted') and key!='D':
        result=p.submitted(row,key,i,j,k,money,lot,cfg)
        if result is None:
            return None
        opening,q=result
    else:
        opening=p.open[i,j,k]
        if not np.isfinite(opening):
            assert row['status']=='no_open'
            return None
        q=(money//amount(opening,lot,cfg.bp))*lot
    if not q:
        assert row['status']=='sub_lot'
        return None
    assert row['q']==q and row['o']==opening and row['side']==1
    if hasattr(p,'special_replay'):
        return p.special_replay(row,funds,p,cfg,key,i,j,k,opening,q,lot)
    early=0
    if hasattr(p,'attempted') and p.attempted(key,i,j,opening,q,cfg):
        early=getattr(p,'quick',51)+cfg.delay
    missed=early>0 and not any(np.isfinite(p.open[i,j,early:53]))
    if getattr(p,'exit_fallback',False) and key=='C':
        limit=int(sig[key+'anchor'][d,j])
        if limit<224 and not np.isfinite(p.open[i+limit//54,j,46+cfg.delay:53]).any():
            early,missed=limit+cfg.delay,True
    if 'early_due' in row.dtype.names:
        assert row['early_due']==early and row['early_miss']==missed
    request=early if early and not missed else int(sig[key+'anchor'][d,j])
    if request>=54 and hasattr(p,'expected'):
        paid=amount(opening,q,cfg.bp)
        request=p.expected(key,i,j,opening,q,integer(paid)+integer(paid/2000),cfg,request)
    if getattr(p,'exit_fallback',False) and missed:
        request=224
    h=request//54
    assert row['status']==('carry' if h else 'recover')
    assert h or k<request<=52
    due=request%54+cfg.delay*int(h>0 and request%54 in {1,2,46})
    planned=54*h+due
    stop=max(5,h) if getattr(p,'allow_next',False) else h
    if getattr(p,'exit_fallback',False) and key=='A':
        stop=4
    h,t=next((r,t) for r in range(h,stop+1) for t in range(due if r==h else 1,53)
             if np.isfinite(p.open[i+r,j,t]))
    close=p.open[i+h,j,t]
    assert (row['due'],row['sell'],row['x'])==(planned,54*h+t,close)
    a=amount(opening,q,0 if row['route']=='limit' else cfg.bp)
    b=amount(close,q,-cfg.bp)
    pay,bill=integer(a)+integer(a/2000),integer(b)-integer(b/2000)
    assert pay<=funds
    assert (row['debit'],row['credit'],row['fee'],row['net'])==(
        integer(a),integer(b),integer(a/2000)+integer(b/2000),bill-pay)
    gain=amount(close,q,0)-amount(opening,q,0)
    assert row['gross']==(1 if gain>=0 else -1)*integer(abs(gain))
    assert row['over_in']==(q*100>p.volume[i,j,k]*cfg.participation)
    assert row['over_out']==(q*100>p.volume[i+h,j,t]*cfg.participation)
    marked=[p.close[l,j,np.flatnonzero(np.isfinite(p.close[l,j]))[-1]] for l in range(i,i+h)]
    assert np.array_equal(row['marks'][:h],marked) and not row['marks'][h:].any()
    assert row['mark']==(marked[0] if h else 0)
    net=np.diff([pay]+[integer(amount(m,q,0)) for m in marked]+[bill])
    assert np.array_equal(net[1:],row['future_net'][:h]) and not row['future_net'][h:].any()
    assert row['next_net']==net[1:].sum() and net.sum()==bill-pay
    bars=np.isfinite(p.close[i:i+h+1,j])
    span=bars.copy()
    span[0,:k]=False
    span[-1,t:]=False
    held=span.sum(axis=1)
    assert held[0]==row['bars'] and np.array_equal(held[1:],row['future_bars'][:h])
    assert not row['future_bars'][h:].any() and row['next_bars']==(held[1] if h else 0)
    exp=held/bars.sum(axis=1)*integer(a)/cfg.reserve
    v=p.market[i,k,0]
    exit_price=p.market[i+h,t,0]
    index_gain=(exit_price/v-1)*integer(a)
    return net,exp,bill-pay-index_gain


def replay(p,sig,b,key,cfg,entry,funds):
    shape=len(p.days),M
    net=np.zeros(shape,np.int64)
    exp=np.zeros(shape)
    live=np.zeros(shape,bool)
    residual=np.full(shape,np.nan)
    days,js=np.nonzero(sig[key+'signal'])
    assert np.array_equal(b['day'],days) and np.array_equal(b['j'],js)
    interest=claims=0
    for row in b:
        d,j=int(row['day']),int(row['j'])
        size=None
        if hasattr(p,'check_weight'):
            prior=b[b['day']<d]
            if hasattr(p,'history'):
                prior=p.history[(p.history['q']>0)&(p.history['sell']<54*(d-p.history['day']))]
            size=p.check_weight(key,d,j,prior)
            assert row['effective']==size
        limit=funds[d,j]
        if hasattr(p,'peer'):
            limit=min(limit,funds[d,p.peer[key,d+p.first,j]])
        ans=exact(row,int(limit),p,cfg,sig,key,entry+cfg.delay,size)
        if ans is None:
            assert all(row[k]==0 for k in ('q','debit','credit','net','next_net','fee'))
            assert not row['future_net'].any() and row['sell']==-1
            continue
        cash,time,value=ans
        span=slice(d,d+len(cash))
        assert not live[span,j].any()
        net[span,j]=cash
        exp[span,j]=time
        live[span,j]=True
        residual[d,j]=value
        for i in range(d+1,d+len(cash)):
            qty=int(row['q'])
            if 'trim_q' in b.dtype.names and i-d>row['trim_sell']//54:
                qty-=int(row['trim_q'])
            interest+=row['debit']*p.rf[i]*(qty/int(row['q']))/100
            claims+=integer(p.payouts.get((i,j),Fraction(0))*qty)
    return net,exp,live,residual,interest,claims


def settled(book,cfg,days):
    moves=np.zeros((days+1,M),np.int64)
    for r in book[book['q']>0]:
        moves[r['day']+r['sell']//54+1,r['j']]+=r['net']
    return cfg.reserve+moves[:-1].cumsum(axis=0)


def audit(p,name,n,output,folder):
    records=[x for x in map(json.loads,(folder/'journal.jsonl').read_text().splitlines()) if x['id']==name]
    assert [x['state'] for x in records]==['START','COMPLETE']
    loc=TEMP/name
    for k,v in records[1]['output'].items():
        assert sha(loc/k)==v
    result=json.loads((loc/'summary.json').read_text())
    assert result['number']==n and result['reference_sha']==sha(TEMP/'calendar02a'/'reference.npz')
    with np.load(loc/'signals.npz') as data:
        sig=dict(data)
    assert np.array_equal(sig['days'],p.days.values) and np.array_equal(sig['rf'],p.rf)
    from . import verify_path,verify_more,verify_end
    methods=vars(verify_more) if n>=199 else vars(verify_path) if n>=186 else globals()
    if n>=211:
        methods=vars(verify_end)
    entry=methods['verify'+str(n)](p,sig)
    active_ref,ref=read(p.days)
    p.payouts={}
    for v in payouts().itertuples():
        d=(p.calendar<=v.last_cum_date).sum()-p.first
        key=d,NAMES.index(v.ticker)
        p.payouts[key]=p.payouts.get(key,Fraction(0))+Fraction(str(v.dps_rub))
    totals,errors,checks={},[],{}
    for sc,cfg in SCENARIOS.items():
        p.scenario=cfg
        report=result['scenarios'][sc]
        with np.load(loc/(sc+'.npz')) as file:
            books=dict(file)
        if getattr(p,'training',False):
            p.history=books['D']
        wallets={k:settled(b,cfg,len(p.days)) for k,b in books.items()}
        totals[sc]={}
        money={}
        indexed={}
        for k,b in books.items():
            group,=[g for g in result['groups'] if k in g]
            funds=np.minimum(cfg.reserve,np.min([wallets[t] for t in group],axis=0))
            net,exp,active,r,cost,claims=replay(p,sig,b,k,cfg,entry[k],funds)
            errors.append(check_metrics(p,cfg,net,exp,active,report['arms'][k]))
            v=report['extra'][k]
            assert abs(cost-v['interest'])<1.e-6 and claims==round(100*v['claims'])
            assert np.allclose(v['market'],[np.nansum(x)/100 for x in np.split(r,[p.split])],atol=1.e-6,rtol=0)
            totals[sc][k]=[len(b),active.sum(),net.sum()]
            money[k]=net
            indexed[k]=r
            if sc=='base':
                a=result['attribution'][k]
                same=active.any(1)&active_ref
                own=active.any(1)&~active_ref
                assert (a['dates'],a['additional'])==(same.sum(),own.sum())
                assert net[same].sum()==round(100*a['net']) and net[own].sum()==round(100*a['outside'])
                assert abs(ref[same].sum()-a['bi'])<1.e-6
                assert abs(ref[~active.any(1)].sum()-a['bi_only'])<1.e-6
        for k,d,shift in result['pairs']:
            daily=(money[k]-money[d]).sum(axis=1)
            t=report['tests'][k]
            unit=cfg.capital//100
            assert np.allclose([a.mean()/unit for a in np.split(daily,[p.split])],t['halves'])
            if sc=='base':
                checks[k]={}
                for size in (10,21,42):
                    lb,pv=sampling(daily+round(shift*unit),p.split,size)
                    checks[k][size]=(lb/unit,pv)
                    other=t['blocks'][str(size)]
                    assert abs(lb/unit-other['lb'])<1.e-10 and pv==other['p']
    record=dict(source=name,summary=sha(loc/'summary.json'),max_error=max(errors),totals=totals,
                bootstrap=checks,comparisons=len(errors)*4)
    write(output/'audit.json',record)
    print(name,record['comparisons'],max(errors),totals['base'])


def verify179(p,sig):
    from series03.verify_orders import up
    x,s,n=up(p)
    e=reserve(p,n,5)
    for k in 'ABCD':
        check(p,sig,k,x,s,e)
        assert np.all(sig[k+'weight']==1)
    for i,j in zip(*np.where(e)):
        series=p.close[i-1:i+5,j,45]
        a=[54*t+46 for t in range(1,5) if series[t+1]>=series[0]]
        c=[54*t+46 for t in range(1,5) if series[t+1]<np.nanmin(series[1:t+1])]
        repeat=p.close[i+1,j,0]>p.close[i+1,j,1]
        dates=[min(a+[278]),278 if repeat else 56,min(c+[278]),62 if repeat else 56]
        for k,r in zip('ABCD',dates):
            assert sig[k+'anchor'][i-p.first,j]==r
    return {k:46 for k in 'ABCD'}


def verify180(p,sig):
    from series03.verify import impulses
    from series02.verify import old_median
    z,s,u=next(impulses(p))
    m=old_median(z)
    e=np.zeros_like(u)
    for j in range(e.shape[1]):
        e[p.first+(-j)%6:-5:6,j]=True
    e&=np.isfinite(z+m)&(s>0)
    masks=[(z<0)&(z-m< -2*s),(z>0)&(z-m>2*s),2*abs(z-m)<=s,e]
    for k,a in zip('ABCD',masks):
        check(p,sig,k,z,s,e,e&a)
        assert np.all(sig[k+'weight']==1) and np.all(sig[k+'anchor']==278)
    return {k:46 for k in 'ABCD'}


def weekly(p):
    import pandas as pd
    from check_signals import robust
    from series02.verify import old_median
    y=pd.DataFrame(p.close[:,:,45])
    i=pd.Series(p.market[:,45,3])
    x=np.log(y/y.shift(5))
    r=x.sub(np.log(i/i.shift(5)),axis=0)
    for j,w in enumerate((x,r,x)):
        z=w.to_numpy()
        s=robust(z)
        a=(s>0)&(z<0)&(z<old_median(z)-2*s)&(x.to_numpy()<0)
        if j==2:
            for t,h in zip(*np.where(a)):
                others=np.delete(z[t],h)
                obs=np.isfinite(others).sum()
                a[t,h]=obs>=12 and (others>0).sum()>obs/2
        yield z,s,a


def verify181(p,sig):
    for (k,d),(z,s,e) in zip(zip('ABC','DTU'),weekly(p)):
        u=reserve(p,e,5)
        for t,h in ((k,278),(d,55)):
            check(p,sig,t,z,s,u)
            assert np.all(sig[t+'weight']==1) and np.all(sig[t+'anchor']==h)
    return {k:46 for k in 'ABCDTU'}


def fixed_filters(p,sig,z,s,e,masks):
    for k,m in zip('ABCD',(*masks,e)):
        check(p,sig,k,z,s,e,e&m)
        assert np.all(sig[k+'weight']==1) and np.all(sig[k+'anchor']==278)
    return {k:46 for k in 'ABCD'}


def verify182(p,sig):
    z,s,u=next(weekly(p))
    y=p.close[:,:,45]
    a,b,c=[np.zeros_like(u) for _ in range(3)]
    for i,j in zip(*np.where(u)):
        v=y[i-5:i+1,j]
        if not np.isfinite(v).all():
            u[i,j]=False
            continue
        loss=[np.log(v[t-1]/v[t]) for t in range(1,6) if v[t-1]>v[t]]
        a[i,j]=max(loss)>=2*sum(loss)/3
        b[i,j]=len(loss)>=4
        c[i,j]=v[-1]<min(v[1:4])<v[-2]<v[0]
    return fixed_filters(p,sig,z,s,reserve(p,u,5),(a,b,c))


def verify183(p,sig):
    v=np.log(p.close[:,:,45]/p.market[:,45,3,None])
    z=np.full_like(v,np.nan)
    s=z.copy()
    for i in range(50,len(v)):
        w=v[i-50:i:5]
        z[i]=v[i]-np.mean(w,axis=0)
        s[i]=np.std(w,axis=0,ddof=1)
    masks={k:np.zeros_like(v,bool) for k in 'ABCD'}
    for t,j in zip(*np.where(z< -2*s)):
        y=z[t-4:t+1,j]
        q=s[t-4:t+1,j]
        if np.all(q>0) and np.isfinite(y).all():
            low=np.flatnonzero(y[:-1]< -2*q[:-1])
            masks['A'][t,j]=len(low)==0
            masks['B'][t,j]=max(y)<0
            masks['C'][t,j]=len(low)>0 and max(low)<3
            masks['D'][t,j]=True
    for k,w in masks.items():
        check(p,sig,k,z,s,reserve(p,w,5))
        assert np.all(sig[k+'weight']==1) and np.all(sig[k+'anchor']==278)
    return {k:46 for k in 'ABCD'}


def source184(p):
    from series02.verify import old_median
    z,s,u=next(weekly(p))
    y=p.close[:,:,45]
    m=old_median(z)
    b=np.zeros_like(u)
    for i,j in zip(*np.where(u)):
        v=y[i-5:i+1,j]
        u[i,j]=np.isfinite(v).all()
        b[i,j]=(np.diff(v)<0).sum()>=4
    return z,s,reserve(p,u,5)&b,m


def verify184(p,sig):
    z,s,e,m=source184(p)
    y=p.close[:,:,45]
    v=np.log(y/p.market[:,45,3,None])
    check(p,sig,'D',z,s,e)
    assert (sig['Danchor']==278).all() and (sig['Dweight']==1).all()
    for k in 'ABC':
        f,a=np.zeros_like(e),np.zeros_like(e)
        due=np.full(e.shape,278)
        for i,j in zip(*np.where(e)):
            target=y[i-5,j]*np.exp(m[i,j]-2*s[i,j])
            for t in range(i+1,i+4):
                ok=dict(A=y[t,j]>y[t-1,j],B=y[t,j]>=target,
                        C=y[t,j]<target and v[t,j]>=v[t-1,j])[k]
                if ok:
                    break
            f[t,j]=True
            a[t,j]=ok
            due[t,j]=54*(i+5-t)+8
        check(p,sig,k,z,s,f,a)
        assert np.array_equal(due[p.first:],sig[k+'anchor']) and (sig[k+'weight']==1).all()
    return {k:46 for k in 'ABCD'}


def verify185(p,sig):
    z,s,u,_=source184(p)
    e=np.roll(u,1,axis=0)
    a,b,c=[np.zeros_like(e) for _ in range(3)]
    y=np.where(p.present[:,:,1:8].sum(2)==7,p.close[:,:,7]-p.open[:,:,1],np.nan)
    for i,j in zip(*np.where(e)):
        if not np.isfinite(y[i,j]):
            continue
        others=np.delete(y[i],j)
        m=np.isfinite(others).sum()
        b[i,j]=y[i,j]<=0 and m>=12 and (others>0).sum()>m/2
        times=[t for t in range(i-40,i) if np.isfinite(y[t,j])][-20:]
        if len(times)<20:
            continue
        def values(t):
            lo=p.low[t,j,1:8]
            return sum(lo*p.volume[t,j,1:8]),(max(p.high[t,j,1:8])-min(lo))/p.open[t,j,1]
        money,width=zip(*(values(t) for t in times))
        v,r=values(i)
        a[i,j]=v>=median(money)
        c[i,j]=r<median(width)
    for k,m in zip('ABCD',(a,b,c,e)):
        check(p,sig,k,np.roll(z,1,0),np.roll(s,1,0),e,m,7)
        assert np.all(sig[k+'weight']==1) and np.all(sig[k+'anchor']==224)
    return {k:8 for k in 'ABCD'}
