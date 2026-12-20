"""Reconstruct fixed-window entries and delayed purchases from the source calendar."""
import numpy as np
from check_signals import robust
from series04.verify import reserve
from series07.verify_late import pressure
from series07.verify_final import protected_fill
from series07.verify_sales import compare
from series07.verify_prior import cash330
from .verify_horizon import earliest_net


def calendar(p):
    reg=np.zeros_like(p.present[:,:,0])
    for j in range(reg.shape[1]):
        reg[p.first+(-j*7)%36::36,j]=True
    return reg


def exposure(p,x,y=None):
    total=np.zeros((2,3))
    for n,r in enumerate(x):
        if not r['q']:
            continue
        d=int(r['day'])
        i=d+p.first
        entry=p.market[i,r['buy'],0]
        def sale(a):
            h,t=divmod(int(a['sell']),54)
            return p.market[i+h,t,0]
        z=r['net']-r['debit']*(sale(r)-entry)/entry
        if y is not None:
            a=y[n]
            assert a['debit']==r['debit']
            z-=a['net']-a['debit']*(sale(a)-entry)/entry
        if np.isfinite(z):
            total[int(d>=p.split)]+=[z/100,r['debit']/100,1]
    return total


def equivalent(x,y,v):
    result=[]
    for (a,u,_),(b,w,_) in zip(x,y):
        result.append((a/max(1,u)-b/max(1,w))*min(u,w))
    assert np.allclose(result,v,rtol=0,atol=1.e-6)


def outside(p,x,y,r):
    z=np.zeros((2,2),np.int64)
    keys=set(zip(x['day'],x['j']))
    for v in y:
        if v['q'] and (v['day'],v['j']) not in keys:
            z[int(v['day']>=p.split)]+=[1,v['net']]
    assert np.array_equal(z/[1,100],r)


def verify347(p,sig):
    reg=calendar(p)
    before=np.isfinite(p.close[:,:,1:43]).all(2)
    entries={}
    for h,arms,direction in [(25,'ATXHWM',True),(46,'BURIYJ',before&(p.close[:,:,42]>p.open[:,:,1])),
                             (46,'CVZK',before&(p.close[:,:,42]<p.open[:,:,1]))]:
        a=p.open[:,:,h-3]
        c=p.close[:,:,h-1]
        z=np.log(c/a)
        z[~np.isfinite(p.close[:,:,h-3:h]).all(2)]=np.nan
        shock=pressure(p,h-3,h)&direction
        flat=(z>=0)&direction&reg
        for n,k in enumerate(arms):
            plan=reserve(p,shock if n<3 else flat if n==3 else reg,4 if n==2 else 8)
            entries[k]=np.where(plan,h,2)[p.first:]
            for name,val in [('signal',plan),('accept',plan&np.isfinite(c))]:
                assert np.array_equal(sig[k+name],val[p.first:])
            for r,val in zip(('reference','shock','scale'),(a,z,robust(z))):
                assert np.allclose(sig[k+r],np.where(plan&(n<3),val,np.nan)[p.first:],equal_nan=True)
            assert np.all(sig[k+'anchor']==(224 if n in (1,2,5) else 440))
            assert np.all(sig[k+'weight']==1) and np.all(sig[k+'target']==np.inf)
    p.submitted=lambda *args:protected_fill(*args,p)
    def prove(b,v,cfg):
        steps={}
        for k,r in b.items():
            assert np.all(r['release']==r['day']+(4 if k in 'XRZ' else 8))
        for k,d in [('W','M'),('Y','J'),('A','T'),('B','U'),('C','V')]:
            compare(p,b[k],b[d],v[k])
            t=steps[k]=exposure(p,b[k],b[d])
            assert np.allclose(t[:,:2],v[k]['step'],atol=1.e-6,rtol=0)
            assert np.array_equal(t[:,2],v[k]['step_n'])
            if k in 'ABC':
                cash330(p,b[k],b[d],v[k])
                f,w,h=dict(A='XWH',B='RYI',C='ZYK')[k]
                equivalent(t,steps[w],v[k]['relative_step'])
                equivalent(exposure(p,b[k]),exposure(p,b[w]),v[k]['ordinary'])
                equivalent(exposure(p,b[k]),exposure(p,b[h]),v[k]['opposite'])
                outside(p,b[k],b[f],v[k]['skipped'])
                outside(p,b[f],b[k],v[k]['added'])
                early=earliest_net(b[k],p.split)-earliest_net(b[f],p.split)
                delta=sum(b[k]['net'])-sum(b[f]['net'])
                assert v[k]['frequent']==[early/100,(delta-early)/100]
    p.prove_pairs=prove
    return entries


def check_bridge(p,x,u,t,cfg,v):
    from audit import amount,integer
    totals={k:[0,0] for k in v if k not in ('year','half')}
    crosses={k:[0,0,0] for k in ('year','half')}
    assert len(x)==len(u)==len(t)
    for a,b,c in zip(x,u,t):
        i,j=int(b['day']),b['j']
        assert (a['trigger_day'],a['day'],a['j'])==(i,i+4,j)
        h=int(i>=p.split)
        for k,r in [('year',p.days[i].year!=p.days[i+4].year),('half',i<p.split<=i+4)]:
            if r:
                crosses[k][0]+=1
                crosses[k][1]+=int(a['q']>0)
                crosses[k][2]+=int(a['net'])
        if b['nday']==-1:
            totals['no_n'][h]+=int(b['net']-c['net'])
        if not (a['q'] and b['q']):
            totals['new'][h]+=int(a['net'])
            totals['missed'][h]+=int(b['net'])
            continue
        assert a['x']==b['x'] and a['sell']+4*54==b['sell'] and b['nday']==-1
        q=int(min(a['q'],b['q']))
        def cost(r):
            price=amount(r['o'],q,cfg.bp)
            return integer(price)+integer(price/2000)
        def proceeds(r):
            price=amount(r['x'],q,-cfg.bp)
            return integer(price)-integer(price/2000)
        totals['common'][h]+=1
        totals['equal_net'][h]+=proceeds(a)-cost(a)
        totals['hold'][h]+=proceeds(b)-proceeds(c)
        totals['extra'][h]+=proceeds(c)-cost(a)
        totals['quote'][h]+=cost(b)-cost(a)
        totals['size'][h]+=int(a['net']-b['net'])-cost(b)+cost(a)
        if all(not r['over_in'] and not r['over_out'] for r in (a,b,c)):
            totals['clean_n'][h]+=1
            totals['clean_gain'][h]+=proceeds(a)-cost(a)
    for k,data in totals.items():
        assert np.array_equal(v[k],[z/(1 if k in ('common','clean_n') else 100) for z in data])
    for k,(n,q,z) in crosses.items():
        assert v[k]==[n,q,z/100]


def delayed(p,sig,slots,filtered,bridge=True):
    from series07.verify_wait import base
    from series03.verify_orders import up
    short,h,values=base(p)
    full=reserve(p,short,8)
    n=reserve(p,up(p)[2],5)
    keys='TUX'+''.join(slots)
    entry,proof={},{}
    for k in keys:
        src=short if k=='X' else reserve(p,calendar(p),4) if k=='W' else full
        off=4 if k in slots and k!='W' else 0
        days=np.full_like(h,-1)
        times=np.full_like(h,2)
        accepted=np.zeros_like(short)
        fields=[np.full(h.shape,np.nan) for _ in values]
        saved=proof[k]={}
        for i,j in zip(*np.where(src)):
            d=i+off
            t=times[d,j]=slots.get(k,h[i,j])
            if k!='W':
                for field,val in zip(fields,values):
                    field[d,j]=val[i,j]
            days[d,j]=i-p.first
            hit=-1 if k in 'XW' else next((z-p.first for z in range(i,i+4) if n[z,j]),-1)
            reason='order'
            if off:
                if hit>=0:
                    reason='N'
                elif filtered and k in 'BC':
                    f=p.close[d,j,1]
                    limit=p.open[i,j,h[i,j]-3] if k=='B' else p.close[d-1,j,45]
                    if not np.isfinite(limit+f):
                        reason='no_price'
                    elif not f<limit:
                        reason='no_confirm'
            if reason=='order' and not np.isfinite(p.close[d,j,t-1]):
                reason='no_guard'
            accepted[d,j]=reason=='order'
            saved[d-p.first,j]=(i-p.first,hit,reason,i-p.first+(4 if k in 'XW' else 8))
        for field,val in [('trigger_day',days),('signal',days>=0),('accept',accepted)]:
            assert np.array_equal(sig[k+field],val[p.first:])
        entry[k]=times[p.first:]
        for field,val in zip(('reference','shock','scale'),fields):
            assert np.allclose(sig[k+field],val[p.first:],rtol=0,atol=1.e-12,equal_nan=True)
        assert np.all(sig[k+'anchor']==(440 if k=='U' else 224))
        assert np.all(sig[k+'weight']==1) and np.all(sig[k+'target']==np.inf)
    p.submitted=lambda *args:protected_fill(*args,p)
    def prove(b,v,cfg):
        for k,book in b.items():
            free={}
            for r in book:
                j=r['j']
                assert proof[k][r['day'],j]==(r['trigger_day'],r['nday'],r['reason'],r['release'])
                assert free.get(j,-1)<r['trigger_day']
                free[j]=r['release']
                if r['reason']!='order':
                    assert r['status']=='filter' and not any(r[f] for f in ('guard','posted','limit','q'))
                if r['q']:
                    assert r['day']+r['sell']//54<=r['release']
        compare(p,b['U'],b['T'],v['U'])
        if not bridge:
            return
        for k in 'ABC':
            check_bridge(p,b[k],b['U'],b['T'],cfg,v[k]['bridge'])
    p.prove_pairs=prove
    return entry


def verify348(p,sig):
    return delayed(p,sig,dict.fromkeys('ABCW',8),True)


def verify349(p,sig):
    from series07.verify_wait import confirm
    entry=delayed(p,sig,dict(L=8,A=2,B=25,C=51),False)
    old=p.prove_pairs
    def prove(b,v,cfg):
        old(b,v,cfg)
        y=b['L']
        for k in 'ABC':
            x=b[k]
            cash330(p,x,y,v[k])
            confirm(p,x,y,v[k],cfg)
            clean=[i for i,(l,r) in enumerate(zip(x,y)) if
                   all(not z['over_in'] and not z['over_out'] for z in (l,r))]
            confirm(p,x[clean],y[clean],v[k]['no_pressure'],cfg)
    p.prove_pairs=prove
    return entry
