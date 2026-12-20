

"""Independent reconstruction of both attempts from historical limits and actual bars."""
from fractions import Fraction
from statistics import median
import numpy as np
from audit import integer
from .verify_late import pressure
from .verify_evening import validate
from .verify_across import confirm,align,relative


def historical(p,i,j,k,cfg):
    x=p.high if cfg.upper else p.low
    sample=[p.volume[t,j,k]*x[t,j,k] for t in range(i-40,i)
            if np.isfinite(x[t,j,k]+p.close[t,j,-1])]
    return Fraction(str(median(sample[-20:]))) if len(sample)>=20 else 0


def first_order(p,i,j,k,funds,cfg):
    limit=historical(p,i,j,k,cfg)
    money=min(Fraction(max(0,int(funds)-2)*20,2001),limit*cfg.participation/100)*cfg.fraction/100
    lots=p.daily[i-20:i,j]
    unit=int(np.gcd.reduce(lots))*cfg.multiple if min(lots)>0 else 0
    bound=Fraction(str(p.close[i,j,45]))*201/200
    if not money or not unit:
        return limit,integer(money),0,0,'no_budget'
    q=unit*(money//(bound*unit*Fraction(10000+cfg.bp,10000)))
    price=p.open[i,j,k]
    reason=('sub_lot' if not q else 'no_open' if not np.isfinite(price) else
            'guard' if Fraction(str(price))>bound else 'carry')
    return limit,integer(money),float(bound),q,reason


def again(p,key,i,j,k,cfg,reason):
    if key=='U' or key in 'ABC' and reason not in ('no_open','guard'):
        return 0
    if key in 'CW':
        return 56 if p.close[i+1,j,0]>p.close[i+1,j,1] else 0
    for t in range(k,51):
        value=p.close[i,j,t]
        if key in 'AT':
            return t+1 if np.isfinite(value) else 0
        if t>k and np.isfinite(value) and Fraction(str(value))*200<Fraction(str(p.close[i,j,45]))*201:
            return t+1
    return 0


def verify326(p,sig):
    raw=pressure(p,43,46)
    entries=validate(p,sig,dict.fromkeys('ABCUTVW',raw))
    initial=np.column_stack(np.where(sig['Usignal']))
    def reassign(key,b,cfg,funds,sig):
        signal=np.zeros_like(sig[key+'signal'])
        accept=signal.copy()
        slots=np.full(signal.shape,2)
        anchor=np.full_like(slots,224)
        first=46+cfg.delay
        caps={}
        assert len(b)==len(initial)
        last={}
        for x,(d,j) in zip(b[np.argsort(17*b['trigger_day']+b['j'])],initial):
            i=p.first+d
            assert (x['trigger_day'],x['release'],x['j'])==(d,d+4,j) and d>last.get(j,-1)
            last[j]=d+4
            orig,frozen,price,q,reason=first_order(p,i,j,first,funds[d,j],cfg)
            assert x['frozen']==frozen and 0<=x['limit']<=frozen
            control=key in 'TVW'
            expected=(0,0,0,0,'skipped') if control else (first,first+1 if q else 0,price,q,reason)
            assert (x['primary'],x['expired'],x['first_guard'],x['first_posted'],x['reason'])==expected
            slot=again(p,key,i,j,first,cfg,reason)
            assert x['retry']==(slot+cfg.delay if slot else 0)
            assert x['decision']==(slot-1 if slot else 0)
            if slot and not control:
                assert q>0 and first<=x['decision'] and x['retry']>=x['expired']>0
            if not slot and not control:
                assert x['status']==reason and x['posted']==q and x['guard']==price and x['limit']==frozen
            day=d+slot//54
            assert x['day']==day and funds[day,j]==funds[d,j] and not signal[day,j]
            signal[day,j]=True
            accept[day,j]=bool(slot or not control)
            slots[day,j]=slot%54 if slot else 46
            caps[p.first+day,j]=orig
            anchor[day,j]=54*(d+4-day)+8
            if x['q']:
                assert x['due']==anchor[day,j] and day+int(x['sell'])//54==d+4
            if x['status'] in ('no_budget','filter'):
                assert not x['posted'] and not x['guard']
            if not accept[day,j]:
                assert not x['lot'] and not x['limit']
        current=dict(sig)
        for label,y in zip(('signal','accept','entry','anchor'),(signal,accept,slots,anchor)):
            current[key+label]=y
        p.verify_ceiling=lambda k,i,j,cfg,v:min(v,caps[i,j])
        return current,slots
    def submitted(row,key,i,j,k,money,lot,cfg):
        level=Fraction(str(p.close[i,j,k-cfg.delay-1]))*201/200
        qty=lot*(money//(level*lot*Fraction(10000+cfg.bp,10000)))
        assert (row['posted'],row['guard'])==(qty,float(level))
        o=p.open[i,j,k]
        why=('sub_lot' if not qty else 'no_open' if not np.isfinite(o)
             else 'guard' if Fraction(str(o))>level else '')
        if why:
            assert row['status']==why
            return None
        assert row['route']=='market'
        return o,qty
    def prove(b,v,cfg):
        rows={k:y[np.argsort(17*y['trigger_day']+y['j'])] for k,y in b.items()}
        for k,r in rows.items():
            years=[0,0,0]
            halves=[0,0,0]
            first={}
            amounts=np.zeros((2,2),np.int64)
            planned=posted=0
            for x,u in zip(r,rows['U']):
                m,d=int(x['day']),int(u['day'])
                assert (x['trigger_day'],x['j'])==(d,u['j'])
                if k in 'ABC' and not x['retry']:
                    assert x==u
                first[x['reason']]=first.get(x['reason'],0)+1
                if x['retry']:
                    planned+=1
                    posted+=int(x['posted']>0)
                    if x['q']:
                        amounts[int(d>=p.split)]+=[1,0 if x['over_in'] or x['over_out'] else x['net']]
                for h,valid in enumerate((True,x['q'],x['q'] and u['q'])):
                    if valid:
                        years[h]+=int(p.days[m].year!=p.days[d].year)
                        halves[h]+=int((m<p.split)!=(d<p.split))
            t=v[k]
            assert (t['years'],t['halves_crossed'],t['first'])==(years,halves,first)
            assert (t['scheduled'],t['attempts'])==(planned,posted)
            assert np.array_equal(amounts[:,0],t['recovery']) and np.array_equal(amounts[:,1]/100,t['available'])
            if k in 'ABC':
                for ref,z in [('U',t),('TVW'['ABC'.index(k)],t['later'])]:
                    confirm(p,align(p,r),align(p,rows[ref]),z,cfg)
                    relative(p,r,rows[ref],z)
        for k,h in zip('ABC','TVW'):
            own,ctrl=rows[k],rows[h]
            for a,c in zip(own[own['retry']>0],ctrl[own['retry']>0]):
                for field in ('decision','retry','trigger_day','day','j','buy','limit','posted','guard','status','q','net'):
                    assert a[field]==c[field]
    p.reschedule=reassign
    p.submitted=submitted
    p.prove_pairs=prove
    return entries
