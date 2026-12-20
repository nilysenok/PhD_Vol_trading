

"""Reconstruct the maximum reserve and the later observed deadlines."""
import numpy as np
from audit import integer,amount
from series03.verify_orders import up
from series04.verify import reserve
from .verify_wait import base,protect,confirm
from .verify_prior import cash330
from .verify_sales import compare


def verify332(p,sig):
    raw=base(p)
    dates=reserve(p,raw[0],8)
    n=reserve(p,up(p)[2],5)
    def slot(key,i,j,h):
        return h,True
    entries=protect(p,sig,raw,'X',slot,{})
    old=p.submitted
    template=dict(sig)
    for k in 'ABCTU':
        assert np.all(sig[k+'anchor']==440)
        template[k+'anchor']=sig['Xanchor']
    entries.update(protect(p,template,(dates,*raw[1:]),'ABCTU',slot,{}))
    current=p.submitted
    p.submitted=lambda row,k,*args:(old if k=='X' else current)(row,k,*args)
    def event(i,j):
        hits=np.flatnonzero(n[i:i+4,j])
        return i+int(hits[0]) if len(hits) else -1
    def expected(k,i,j,o,q,cost,cfg,limit):
        assert entries[k][i-p.first,j]+cfg.delay<=44
        if k in 'XU':
            return limit
        t=event(i,j)
        if k=='T' or t==-1:
            return 224
        f=p.close[t+1,j,1]
        if k=='A':
            if np.isfinite(f) and p.close[t+1,j,0]>f:
                return 278+(t-i)*54
            return 224
        if k=='B' or not np.isfinite(f) or f<p.close[t,j,45]:
            return 62+(t-i)*54
        return 224
    p.expected=expected
    def prove(b,v,cfg):
        for k,r in b.items():
            deposit=np.zeros(2)
            events=np.zeros((4,3),np.int64)
            end={}
            for x in r:
                d,j=int(x['day']),x['j']
                assert x['release']==d+(4 if k=='X' else 8) and end.get(j,-1)<d
                end[j]=x['release']
                day=event(p.first+d,j) if k!='X' and x['q'] else -1
                assert x['nday']==(-1 if day<0 else day-p.first)
                if x['q']:
                    assert x['buy']<45 and d+int(x['sell'])//54<=x['release']
                    part=int(d>=p.split)
                    deposit[part]+=int(x['net'])/100
                    for date in range(d+1,d+int(x['sell'])//54+1):
                        deposit[part]-=x['debit']*p.rf[date]/100
                    if day>=0:
                        marked=integer(amount(p.close[day,j,45],int(x['q']),0))
                        paid=amount(x['o'],int(x['q']),cfg.bp)
                        first=marked-integer(paid)-integer(paid/2000)
                        events[day-p.first-d]+=[1,first,int(x['net'])-first]
            assert np.allclose(v[k]['adjusted'],deposit,atol=1.e-6,rtol=0)
            for name,col,scale in zip(('by_lag','early','late'),events.T,(1,100,100)):
                assert np.array_equal(v[k][name],col/scale)
            if k in 'ABC':
                cash330(p,r,b['T'],v[k])
                compare(p,r,b['T'],v[k])
                compare(p,r,b['U'],v[k]['long'])
        keep={(r['day'],r['j']) for r in b['T']}
        only=[r for r in b['X'] if (r['day'],r['j']) not in keep]
        z=v['T']
        assert z['only']==len(only) and z['edge']==sum(int(r['day'])>=len(p.days)-8 for r in only)
        assert z['count_omitted']==sum(r['q']>0 for r in only)
        assert z['omitted']==sum(int(r['net']) for r in only)/100
        assert z['retained_delta']==(sum(b['T']['net'])-sum(b['X']['net'])+round(100*z['omitted']))/100
    p.prove_pairs=prove
    return entries


def protected_fill(row,key,i,j,k,money,lot,cfg,p):
    from fractions import Fraction
    guard=Fraction(str(p.close[i,j,k-cfg.delay-1]))*201/200
    qty=lot*(money//(guard*lot*Fraction(10000+cfg.bp,10000)))
    assert (row['posted'],row['guard'])==(qty,float(guard))
    o=p.open[i,j,k]
    issue=('sub_lot' if qty==0 else 'no_open' if not np.isfinite(o)
           else 'guard' if Fraction(str(o))>guard else '')
    if issue:
        assert row['status']==issue
        return None
    assert row['route']=='market'
    return o,qty


def flow_check(p,x,y,t,cfg):
    term=np.zeros(2,np.int64)
    def group(z):
        return {(r['day'],r['j'],r['buy']):r for r in z if r['q']}
    left,right=group(x),group(y)
    flow=np.zeros((2,3),np.int64)
    value=flow.copy()
    for pos in left.keys()|right.keys():
        a,b=left.get(pos),right.get(pos)
        idx=int(pos[0]>=p.split)
        h=0 if b is None else 2 if a is None else 1
        flow[idx,h]+=1
        if h==1:
            assert a['o']==b['o']
            for side,row in ((1,a),(-1,b)):
                proceeds=amount(row['x'],int(min(a['q'],b['q'])),-cfg.bp)
                term[idx]+=side*(integer(proceeds)-integer(proceeds/2000))
        value[idx,h]+=a['net'] if h==0 else b['net'] if h==2 else a['net']-b['net']
    assert np.array_equal(term/100,t['term']) and np.array_equal((value[:,1]-term)/100,t['size'])
    assert np.array_equal(flow,t['flow']) and np.array_equal(value/100,t['amount'])
    def amounts(rows):
        totals=np.zeros((2,2))
        for r in rows.values():
            i=p.first+r['day']
            a=p.market[i,r['buy'],0]
            b=p.market[i+r['sell']//54,r['sell']%54,0]
            if np.isfinite(a+b):
                totals[int(r['day']>=p.split)]+=[r['net']-r['debit']*(b-a)/a,r['debit']]
        return totals
    scaled=[(a/max(1,u)-b/max(1,w))*min(u,w)/100 for (a,u),(b,w) in zip(amounts(left),amounts(right))]
    assert np.allclose(t['scaled'],scaled,atol=1.e-6,rtol=0)


def verify333(p,sig):
    from series05.verify_loss import hits
    from series06.verify_pause import original_group
    from series06.verify_mix import merged
    from .verify_late import pressure
    from .verify_retry import historical
    from check_signals import robust
    z,s,m=hits(p)
    strong=original_group(p,m)
    evening=pressure(p,49,51)
    code=dict(A=merged(p,strong,evening),B=m.astype(int),C=m.astype(int),T=m.astype(int),
              U=2*reserve(p,evening,4))
    for i,j in zip(*np.where(m&~strong)):
        if evening[i+2,j]:
            assert not code['C'][i+2,j]
            code['C'][i+2,j]=3
    y=p.close[:,:,50]
    r=np.log(y/np.roll(y,1,axis=0))
    r[0]=np.nan
    w=robust(r)
    slots={}
    for k,index in code.items():
        yes=index>0
        for label,a in [('origin',index),('signal',yes),('accept',yes),('entry',np.where(index>=2,51,2))]:
            assert np.array_equal(sig[k+label],a[p.first:])
        slots[k]=sig[k+'entry']
        for field,a,b in zip(('reference','shock','scale'),(p.close[:,:,45],z,s),(y,r,w)):
            val=np.where(yes,np.where(index==1,np.roll(a,1,axis=0),b),np.nan)
            assert np.allclose(sig[k+field],val[p.first:],atol=1.e-12,rtol=0,equal_nan=True)
        assert np.isposinf(sig[k+'target']).all() and (sig[k+'weight']==1).all()
        due=np.where((index==1)&~strong,62,np.where(index==3,116,224))
        assert np.array_equal(sig[k+'anchor'],due[p.first:])
        last=np.where(yes,np.arange(len(index))[:,None]-p.first+4-2*(index==3),-1)
        assert np.array_equal(sig[k+'release'],last[p.first:])
    enabled={}
    def snapshot(b,cfg):
        p.primary={(x['day'],x['j']):x for x in b['T']}
    p.snapshot=snapshot
    def reassign(k,b,cfg,funds,sig):
        entry=slots[k].copy()
        anchor=sig[k+'anchor'].copy()
        reduced=set()
        actual={}
        end={}
        for x in b:
            d,j=int(x['day']),x['j']
            i=p.first+d
            origin=code[k][i,j]
            episode=d-2 if origin==3 else d
            assert (x['origin'],x['episode'],x['release'])==(origin,episode,episode+4)
            assert x['sell']<0 or d+int(x['sell'])//54<=x['release']
            ok=True
            if origin==3:
                initial=actual[episode,j]
                assert end[j]==episode+4 and initial['origin']==1
                ok=initial['q']>0 and episode+int(initial['sell'])//54<d
            else:
                assert d>end.get(j,-1)
                end[j]=d+4
            enabled[k,d,j]=int(ok)
            actual[d,j]=x
            fields=('primary','frozen','first_posted','first_guard','expired','reason','retry')
            if k=='B':
                a=p.primary[d,j]
                again=a['status']=='guard' and a['posted']>0 and evening[i,j]
                target=(2+cfg.delay,a['limit'],a['posted'],a['guard'],3+cfg.delay if a['posted'] else 0,
                        a['status'],51+cfg.delay if again else 0)
                assert tuple(x[f] for f in fields)==target and x['limit']<=x['frozen']
                if again:
                    assert not a['q'] and x['retry']>x['expired']>0
                    entry[d,j],anchor[d,j]=51,224
                    reduced.add((i,j))
                else:
                    for field in ('q','buy','sell','net','status','guard','posted','debit'):
                        assert x[field]==a[field]
            else:
                assert not any(x[f] for f in fields)
            if x['status'] in ('filter','no_budget'):
                assert not x['posted'] and not x['guard']
        p.verify_ceiling=lambda k,i,j,cfg,v:min(v,historical(p,i,j,2+cfg.delay,cfg)) if (i,j) in reduced else v
        update=dict(sig)
        update[k+'entry'],update[k+'anchor']=entry,anchor
        return update,entry
    p.reschedule=reassign
    p.check_weight=lambda k,d,j,prior:enabled[k,d,j]
    p.submitted=lambda *args:protected_fill(*args,p)
    def prove(b,v,cfg):
        for k in 'ABC':
            x=b[k]
            t=v[k]
            dates=np.zeros((2,2),np.int64)
            for a in x:
                if a['q'] and a['buy']>=51:
                    dates[int(a['day']>=p.split)]+=[1,a['net']]
            assert np.array_equal(dates[:,0],t['late_count']) and np.array_equal(dates[:,1]/100,t['late_net'])
            assert (t['again'],t['first_guard'])==((x['retry']>0).sum(),(x['reason']=='guard').sum())
            flow_check(p,x,b['T'],t['morning'],cfg)
            flow_check(p,x,b['U'],t['evening'],cfg)
    p.prove_pairs=prove
    return slots


def verify334(p,sig):
    from .verify_trim_day import replay
    entries=protect(p,sig,base(p),'ABCTU',lambda k,i,j,h:(h,True),{})
    p.special_replay=replay
    def prove(b,v,cfg):
        for k,r in b.items():
            t=v[k]
            counts=np.zeros(2,int)
            fees=np.zeros(3,np.int64)
            net=np.zeros((2,2),np.int64)
            pair=[0,0]
            cash=np.zeros(2)
            for x,a,u in zip(r,b['T'],b['U']):
                m=int(x['day']>=p.split)
                for f in ('day','j','q','buy','debit','guard','posted','o','fee_buy'):
                    assert x[f]==a[f]
                fees+=[x['fee_buy'],x['trim_fee'],x['fee_final']]
                if not x['q']:
                    assert not any(x[f] for f in x.dtype.names if f.startswith('trim_'))
                    continue
                q=x['trim_q']
                if q:
                    counts[m]+=1
                elif k in 'ABC':
                    assert x['net']==a['net']
                net[:,m]+=[x['net']-a['net'],x['net']-u['net']]
                i=p.first+a['day']
                def adj(r):
                    end=p.market[i+r['sell']//54,r['sell']%54,0]
                    if r['trim_q']:
                        price=p.market[i+r['trim_sell']//54,r['trim_sell']%54,0]
                        end=(price*r['trim_q']+end*(r['q']-r['trim_q']))/r['q']
                    return r['net']-r['debit']*(end/p.market[i,r['buy'],0]-1)
                diff=adj(x)-adj(a)
                if np.isfinite(diff):
                    pair[m]+=1
                    cash[m]+=diff/100
            assert np.array_equal(t['reduced'],counts) and np.array_equal(t['fees'],fees/100)
            assert t['ready']==sum(r['trim_due']>0) and t['miss']==sum(r['trim_miss'])
            if k in 'ABC':
                assert np.array_equal(t['profit'],net/100)
                assert t['paired']==pair and np.allclose(t['equal'],cash,atol=1.e-6,rtol=0)
    p.prove_pairs=prove
    return entries
