"""Rebuild the assignment from a sorted set of six completed closes."""
import numpy as np
from audit import integer,amount
from series04.verify import reserve
from series07.verify_final import protected_fill
from series08.verify_fixed import exposure,equivalent
from series08.verify_horizon import earliest_net


def basis(p,h):
    prev=np.sort(p.close[:,:,h-9:h-3],axis=2)
    a,b=prev[:,:,0],prev[:,:,-1]
    ref=.5*(prev[:,:,2]+prev[:,:,3])
    return a,ref,b,p.open[:,:,h-3],p.close[:,:,h-1]


def standard(p,h):
    a,m,b,o,c=basis(p,h)
    full=np.isfinite(p.close[:,:,h-9:h]).all(2)
    return full&(o>=a)&(o<=b)&(c<a)&(m-c>b-a)&(99*m>100*c)


def assignment(p,select):
    h=np.zeros(p.close.shape[:2],int)
    for t in range(43,9,-3):
        h[select(p,t)]=t
    return h


def usual(p):
    schedule=np.zeros(p.close.shape[:2],int)
    for j in range(17):
        for d in range((-7*j)%24,len(p.days),24):
            schedule[p.first+d,j]=10+((d+7*j)%288)//8
    return schedule


def close_hit(p,i,j,h,mid):
    return next((t for t in range(h,51) if p.close[i,j,t]>=mid),-1)


def prepare(p,sig,calendar,exit_order,reference=None,approved=None,all_days=False):
    entries={}
    bounds={}
    for k,times in calendar.items():
        use=reserve(p,times>0,1)
        if all_days:
            use=times>0
            use[:p.first]=False
            use[-1]=False
        h=entries[k]=np.where(use,times,2)[p.first:]
        assert np.array_equal(h,sig[k+'entry'])
        mask=use[p.first:]
        assert np.array_equal(mask,sig[k+'signal'])
        low,mid,high,end=[np.full(mask.shape,np.nan) for _ in range(4)]
        for d,j in zip(*np.where(mask)):
            i=p.first+d
            t=h[d,j]
            t0=reference[k][i,j] if reference and k in reference else t
            v=np.sort(p.close[i,j,t0-9:t0-3])
            # Missing input at an ordinary clock leaves the summary undefined.
            line=p.close[i,j,t0-9:t0-3]
            if np.isfinite(line).all():
                low[d,j],mid[d,j],high[d,j]=v[0],(v[2]+v[3])/2,v[5]
            end[d,j]=p.close[i,j,t-1]
        bounds[k]=(low,mid,high)
        eligible=mask&np.isfinite(end)
        if approved:
            eligible=approved(k,eligible,low,mid,end)
        assert np.array_equal(sig[k+'accept'],eligible)
        for field,v in [('reference',mid),('shock',end-mid),('scale',high-low)]:
            assert np.allclose(v,sig[k+field],equal_nan=True,rtol=0,atol=1.e-12)
        assert (sig[k+'weight']==1).all() and (sig[k+'anchor']==62).all()
        assert np.isposinf(sig[k+'target']).all()
    p.submitted=lambda *args:protected_fill(*args,p)
    def attempted(k,i,j,o,q,cfg):
        t=int(entries[k][i-p.first,j])+cfg.delay
        m=bounds[k][1][i-p.first,j]
        target=exit_order(p,k,i,j,t,close_hit(p,i,j,t,m),cfg)
        if target:
            p.quick=target-cfg.delay
        return bool(target)
    p.attempted=attempted
    def validate(b,v,cfg):
        for k,r in b.items():
            for a in r:
                d,j=int(a['day']),a['j']
                t=entries[k][d,j]
                assert a['known_at']==54*d+t
                if not all_days:
                    assert a['release']==d+1
                expected=np.array([x[d,j] for x in bounds[k]])
                assert np.allclose([a['floor'],a['center'],a['roof']],expected,
                                   equal_nan=True,rtol=0,atol=1.e-12)
                if a['q']:
                    assert a['hit']==close_hit(p,p.first+d,j,t+cfg.delay,expected[1])
                    if a['sell']<54:
                        assert not a['next_net'] and not a['future_net'].any()
                else:
                    assert a['hit']==-1 and not a['early_due'] and not a['early_miss']
                    if a['status'] in ('no_budget','filter'):
                        assert not a['guard'] and not a['posted']
    p.prove_pairs=validate
    return entries


def paired(p,x,y,v):
    assert len(x)==len(y)
    for label in ('day','j','buy','limit','posted','guard','o','q','debit','hit'):
        assert np.array_equal(x[label],y[label])
    change=x['sell']!=y['sell']
    clean=~(x['over_in']|x['over_out']|y['over_out'])
    total=x['net']-y['net']
    for side,mask in enumerate((x['day']<p.split,x['day']>=p.split)):
        assert change[mask].sum()==v['changes'][side] and (change&clean&mask).sum()==v['clean_n'][side]
        assert total[mask].sum()==round(100*v['profit'][side])
        assert total[clean&mask].sum()==round(100*v['clean'][side])
    index=exposure(p,x,y)
    assert np.array_equal(v['paired'],index[:,2])
    assert np.allclose(v['equal'],index[:,0],rtol=0,atol=1.e-6)


def movement(p,r,cfg):
    totals=np.zeros((2,7),np.int64)
    for a in r[r['q']>0]:
        t=int(a['hit'])
        d,j=int(a['day']),a['j']
        row=totals[int(d>=p.split)]
        if t<0:
            row[3]+=1
            row[4]+=a['net']
        else:
            assert t<a['sell']
            level=integer(amount(p.close[p.first+d,j,t],int(a['q']),0))
            sale=amount(a['x'],int(a['q']),-cfg.bp)
            after=integer(sale)-integer(sale/2000)-level
            row[:3]+=[1,a['net']-after,after]
        row[5]+=int(a['early_due']>0 and a['sell']>=54)
        row[6]+=int(a['due']!=a['sell'])
    return totals/[1,100,100,1,100,1,1]


def verify378(p,sig):
    def sale(p,k,i,j,b,t,cfg):
        if k in ('T','W'):
            return 51+cfg.delay
        if k=='B' or k=='C' and t<0:
            return 0
        return b+6 if k=='A' else t+1+cfg.delay
    h=assignment(p,standard)
    entries=prepare(p,sig,dict(dict.fromkeys('ABCT',h),W=usual(p)),sale)
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            paired(p,b[k],b['T'],v[k])
            equivalent(exposure(p,b[k]),exposure(p,b['W']),v[k]['ordinary'])
            early=earliest_net(b[k],p.split)-earliest_net(b['W'],p.split)
            late=b[k]['net'].sum()-b['W']['net'].sum()-early
            assert v[k]['cash']==[early/100,late/100]
            if k in 'BC':
                assert np.array_equal(v[k]['path'],movement(p,b[k],cfg))
    p.prove_pairs=prove
    return entries


def verify379(p,sig):
    from .verify_select import verify379
    return verify379(p,sig)


def verify380(p,sig):
    from .verify_select import verify380
    return verify380(p,sig)


def verify381(p,sig):
    from .verify_select import validate
    def select(p,t,k):
        lo,_,hi,_,c=basis(p,t)
        prev=p.low[:,:,t-9:t-3]
        if k=='A':
            condition=(prev>c[:,:,None]).all(2)
        elif k=='B':
            condition=lo>np.maximum(p.open[:,:,t-1],c)
        else:
            bottom=np.minimum(p.low[:,:,t-3],p.low[:,:,t-2])
            condition=((prev>bottom[:,:,None]).all(2)&(p.low[:,:,t-1]>bottom)
                       &(bottom<c)&(hi-lo<=c-bottom))
        return standard(p,t)&condition
    return validate(p,sig,dict({k:lambda p,h,k=k:select(p,h,k) for k in 'ABC'},T=standard))


def verify382(p,sig):
    from .verify_select import validate
    ok={t:standard(p,t) for t in range(10,44,3)}
    f=assignment(p,standard)
    schedule={k:np.zeros_like(f) for k in 'ABC'}
    reset=np.zeros_like(f)
    for i,j in zip(*np.where(f)):
        t=f[i,j]
        line=p.close[i,j]
        lo,_,m,n,_,hi=sorted(line[t-9:t-3])
        mid=(m+n)/2
        rec=next((k for k in range(t,40) if line[k]>=mid),0)
        if not rec:
            continue
        reset[i,j]=rec
        for h in range(43,t,-3):
            if rec>=h-3:
                continue
            if ok[h][i,j]:
                schedule['A'][i,j]=h
                if rec<h-9:
                    schedule['C'][i,j]=h
            if t<=19 and np.isfinite(line[h-9:h]).all() and lo<=p.open[i,j,h-3]<=hi:
                c=line[h-1]
                if c<lo and mid-c>hi-lo and 100*c<99*mid:
                    schedule['B'][i,j]=h
    events={k:lambda p,h,k=k:schedule[k]==h for k in 'ABC'}
    entries=validate(p,sig,dict(events,T=standard),reference={'B':f})
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        first={(a['day'],a['j']):a for a in b['T'] if a['q']}
        for k,r in b.items():
            if k not in 'ABC':
                assert not r['reset'].any()
                continue
            assert np.array_equal(reset[r['day']+p.first,r['j']],r['reset'])
            check=np.zeros((2,3),np.int64)
            for a in r:
                other=first.get((a['day'],a['j']))
                if not a['q'] or other is None:
                    continue
                q=min(a['q'],other['q'])
                m=check[int(a['day']>=p.split)]
                for sign,t in ((1,a),(-1,other)):
                    buy=amount(t['o'],q,cfg.bp)
                    sale=amount(t['x'],q,-cfg.bp)
                    m+=sign*np.array([-integer(buy)-integer(buy/2000),
                                       integer(sale)-integer(sale/2000),t['net']])
            check[:,2]-=check[:,:2].sum(1)
            assert np.array_equal(check/100,v[k]['timing'])
    p.prove_pairs=prove
    return entries


def verify383(p,sig):
    from .verify_select import validate
    def shape(p,t,key):
        low,_,high,o,c=basis(p,t)
        first,second=np.moveaxis(p.close[:,:,t-3:t-1],2,0)
        down,mid,end=o-first,first-second,second-c
        options=dict(A=(high<=p.open[:,:,t-1])&(high!=low),
                     B=(down>0)&(mid<0)&(second<o)&(c<first),
                     C=(down>0)&(mid>0)&(end>mid))
        return standard(p,t)&options[key]
    return validate(p,sig,dict({k:lambda p,h,k=k:shape(p,h,k) for k in 'ABC'},T=standard))


def verify384(p,sig):
    from .verify_select import verify384
    return verify384(p,sig)


def complete_prior(p,t):
    return np.isfinite(p.close[:-1,:,t-9:t-3]).all(2)


def verify385(p,sig):
    from .verify_select import validate
    clocks={k:np.zeros(p.close.shape[:2],int) for k in 'ABCTU'}
    for t in range(43,9,-3):
        today=standard(p,t)
        clocks['T'][today]=t
        lo,m,hi,_,c=basis(p,t)
        a=complete_prior(p,t)&(lo[1:]<=m[:-1])&(m[:-1]<=hi[1:])
        clocks['A'][1:][today[1:]&a]=t
        yesterday=p.close[:-1,:,53]
        clocks['C'][1:][today[1:]&(99*yesterday>100*c[1:])]=t
        for i,j in zip(*np.where(today[:-1])):
            if not np.isfinite(p.close[i+1,j,t-9:t]).all():
                continue
            if any(z>=m[i,j] for z in p.close[i,j,t:53]):
                clocks['U'][i+1,j]=t
                if today[i+1,j]:
                    clocks['B'][i+1,j]=t
    return validate(p,sig,clocks)


def verify386(p,sig):
    from fractions import Fraction as F
    from .verify_select import validate
    def allowed(k,active,low,mid,end):
        result=active.copy()
        if k in 'AC':
            for i,j in zip(*np.where(active)):
                c=F(str(end[i,j]))*201/200
                level=F(str((low if k=='A' else mid)[i,j]))
                s,n=(2,1) if k=='A' else (12,2)
                result[i,j]=c*((10000+s)*2001)**n<level*((10000-s)*1999)**n
        return result
    h=assignment(p,standard)
    entry=validate(p,sig,dict.fromkeys('ABCT',h),approved=allowed)
    def submitted(a,key,i,j,t,cash,lot,cfg):
        if key!='B':
            return protected_fill(a,key,i,j,t,cash,lot,cfg,p)
        b=t-cfg.delay
        initial=F(str(p.close[i,j,b-1]))*201/200
        price=min(p.close[i,j,b-9:b-3])
        limit=min(initial,F(str(price))*9998*1999/(10002*2001))
        q=lot*(cash//(initial*lot*F(10000+cfg.bp,10000)))
        assert a['guard']==float(limit) and a['posted']==q
        x=p.open[i,j,t]
        if q and np.isfinite(x) and F(str(x))<=limit:
            assert a['route']=='market'
            return x,q
        assert a['status']==('sub_lot' if not q else 'no_open' if not np.isfinite(x) else 'guard')
        return None
    p.submitted=submitted
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        for k in 'ABC':
            lost={}
            for a,x in zip(b[k],b['T']):
                assert (a['day'],a['j'],a['buy'])==(x['day'],x['j'],x['buy'])
                if x['q'] and not a['q']:
                    t=lost.setdefault(a['status'],[0,0])
                    t[0]+=1
                    t[1]+=x['net']
            assert {h:[n,m/100] for h,(n,m) in lost.items()}==v[k]['lost']
    p.prove_pairs=prove
    return entry


def verify387(p,sig):
    from .verify_select import validate,with_timing
    f=assignment(p,standard)
    def accept(k,mask,low,mid,end):
        if k not in 'ABC':
            return mask
        response=mask.copy()
        for d,j in zip(*np.where(mask)):
            i=p.first+d
            h=f[i,j]
            last=p.close[i,j,h]
            before=p.close[i,j,h-1]
            if k=='A':
                yes=before<last<mid[d,j]
            elif k=='B':
                yes=before<=last and min(p.low[i,j,h-3:h])>p.low[i,j,h]
            else:
                yes=low[d,j]>p.high[i,j,h]
            response[d,j]=yes
        return response
    clocks=dict(dict.fromkeys('ABCT',np.where(f>0,f+1,0)),U=f)
    t=validate(p,sig,clocks,reference=dict.fromkeys('ABCT',f),approved=accept,initial=f)
    return with_timing(p,t,'U','ABCT')


def verify388(p,sig):
    from .verify_milestone import verify388
    return verify388(p,sig)


def verify389(p,sig):
    from .verify_milestone import verify389
    return verify389(p,sig)


def verify390(p,sig):
    from .verify_milestone import verify390
    return verify390(p,sig)


def verify391(p,sig):
    from .verify_milestone import verify391
    return verify391(p,sig)


def verify392(p,sig):
    from .verify_milestone import verify392
    return verify392(p,sig)


def verify393(p,sig):
    from .verify_milestone import verify393
    return verify393(p,sig)


def verify394(p,sig):
    from .verify_impulse import verify394
    return verify394(p,sig)


def verify395(p,sig):
    from .verify_impulse import verify395
    return verify395(p,sig)


def verify396(p,sig):
    from .verify_impulse import verify396
    return verify396(p,sig)


def verify397(p,sig):
    from .verify_impulse import verify397
    return verify397(p,sig)


def verify398(p,sig):
    from .verify_impulse import verify398
    return verify398(p,sig)


def verify399(p,sig):
    from .verify_impulse import verify399
    return verify399(p,sig)


def verify400(p,sig):
    from .verify_impulse import verify400
    return verify400(p,sig)


def verify401(p,sig):
    from .verify_external import verify401
    return verify401(p,sig)


def verify402(p,sig):
    from .verify_external import verify402
    return verify402(p,sig)


def verify403(p,sig):
    from .verify_morning import verify403
    return verify403(p,sig)


def verify404(p,sig):
    from .verify_morning import verify404
    return verify404(p,sig)


def verify405(p,sig):
    from .verify_offer import verify405
    return verify405(p,sig)


def verify406(p,sig):
    from .verify_bid import verify406
    return verify406(p,sig)


def verify407(p,sig):
    from .verify_bid import verify407
    return verify407(p,sig)


def verify408(p,sig):
    from .verify_capacity import verify408
    return verify408(p,sig)


def verify409(p,sig):
    from .verify_capacity import verify409
    return verify409(p,sig)


def verify410(p,sig):
    from .verify_capacity import verify410
    return verify410(p,sig)


def verify411(p,sig):
    from .verify_capacity import verify411
    return verify411(p,sig)


def verify412(p,sig):
    from .verify_free import verify412
    return verify412(p,sig)


def verify413(p,sig):
    from .verify_join import verify413
    return verify413(p,sig)


def verify414(p,sig):
    from .verify_free import verify414
    return verify414(p,sig)


def verify415(p,sig):
    from .verify_join import verify415
    return verify415(p,sig)
