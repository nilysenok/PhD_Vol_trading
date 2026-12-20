"""S2-348: measure the cost of replacing a held position by a new buy on day four."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
import re
import sys

import numpy as np

from audit_exits200 import SCENARIOS
from audit_marks179 import payment, reconstruct
from audit_reversal import HERE, registry, require, signed, trace
from audit_waiting298 import halves


def bridge(t,u,a,q,bp):
    """Return cents per actual trigger. Separate raw prices, adverse adjustment and fees."""
    out={k:np.zeros(len(q),np.int64) for k in ('hold','new','move','impact','fees','loss','before')}
    require(np.all((q>=0)&(q<=a['q'])&(q<=t['q'])&(q<=u['q'])),'common size')
    for i in np.flatnonzero(q):
        n=int(q[i])
        credit,fee=payment(u['x'][i],n,-bp)
        short,sell=payment(t['x'][i],n,-bp)
        cost,buy=payment(a['o'][i],n,bp)
        prev=sum(payment(u['o'][i],n,bp))
        raw_short=payment(t['x'][i],n,0)[0]
        raw_cost=payment(a['o'][i],n,0)[0]
        out['hold'][i]=credit-fee-short+sell
        out['new'][i]=credit-fee-cost-buy
        out['move'][i]=raw_cost-raw_short
        out['impact'][i]=cost-raw_cost+raw_short-short
        out['fees'][i]=buy+sell
        out['loss'][i]=out['hold'][i]-out['new'][i]
        out['before'][i]=short-sell-prev
    require(np.array_equal(out['loss'],out['move']+out['impact']+out['fees']),'repurchase')
    return out


def check_rows(t,u,a,delay,days):
    for k in ('trigger_day','j','release','nday'):
        require(np.array_equal(u[k],a[k]) and np.array_equal(u[k],t[k]),'trigger '+k)
    require(np.array_equal(t['day'],u['day']) and np.array_equal(u['day'],u['trigger_day'])
            and np.array_equal(a['day'],u['day']+4) and np.array_equal(a['release'],u['day']+8),'days')
    for k in ('q','buy','debit'):
        require(np.array_equal(t[k],u[k]),'initial purchase '+k)
    require(np.array_equal(a['reason']=='N',a['nday']>=0),'cancellation')
    f=a['q']>0
    require(np.all((a['buy'][f]==8+delay)&(a['nday'][f]==-1)&(a['q'][f]==a['posted'][f])
                   &(a['o'][f]<=a['guard'][f])),'late purchase')
    paired=f&(t['q']>0)
    require(np.all(a['sell'][paired]+216==u['sell'][paired]) and
            np.all(a['x'][paired]==u['x'][paired]),'final sale')
    same=paired&(a['buy']+216==t['sell'])
    require(np.all(a['o'][same]==t['x'][same]),'same opening')
    cut=np.datetime64('2019-01-01')
    part=days[t['day']]>=cut
    require(np.array_equal(part,days[a['day']]>=cut),'half boundary')
    return part,same


def weights(t,u,a):
    q=np.minimum(t['q'],a['q']).astype(np.int64)
    lot=np.lcm.reduce([np.maximum(1,b['lot'].astype(np.int64)) for b in (t,u,a)])
    require(np.all(lot>0),'lots')
    clean=~np.logical_or.reduce([np.logical_or(b['over_in'],b['over_out']) for b in (t,u,a)])
    return q,lot,clean


def summarise(legs,bp,q,p):
    return dict(count=halves(q>0,p),**{k:halves(v,p) for k,v in bridge(*legs,q,bp).items()})


def audit_group(legs,bp,delay,days,reported):
    t,u,a=legs
    part,same=check_rows(t,u,a,delay,days)
    q,lot,clean=weights(*legs)
    values=bridge(*legs,q,bp)
    pairs=q>0
    total=values['new']-values['hold']-values['before']
    added=np.where(~pairs,a['net'],0)
    skipped=np.where(~pairs,u['net'],0)
    size=np.where(pairs,a['net']-u['net']-total,0)
    require(np.array_equal(total+added-skipped+size,a['net']-u['net']),'all cash')
    results=dict(common=pairs,equal_net=values['new'],hold=values['hold'],extra=-values['loss'],
                 quote=total,size=size,missed=skipped,new=added,clean_n=clean&pairs,
                 clean_gain=values['new']*clean,no_n=(u['net']-t['net'])*(u['nday']==-1))
    for k,v in results.items():
        factor=1 if k in ('common','clean_n') else 100
        require(halves(v,part)==[round(x*factor) for x in reported[k]],k)
    years=days.astype('datetime64[Y]')
    cross=years[u['day']]!=years[a['day']]
    require([int(cross.sum()),int((cross&(a['q']>0)).sum()),int(a['net'][cross].sum())]==
            [*reported['year'][:2],round(100*reported['year'][2])],'year boundary')
    return dict(**summarise(legs,bp,q,part),same=halves(same,part),clean=halves(clean&pairs,part),
                clean_gain=halves(values['new']*clean,part),odd_lot=halves(q%lot!=0,part),
                added=halves(added,part),skipped=halves(skipped,part),size=halves(size,part),
                year=reported['year'])


def delay_effect(base,late,part):
    """Keep the original guard outcomes, and impose the smaller size and joint lot afterwards."""
    books=[*base,*late]
    for b in books:
        for k in ('trigger_day','j','nday'):
            require(np.array_equal(books[0][k],b[k]),'timing keys '+k)
    x,y=[weights(*legs) for legs in (base,late)]
    q=np.minimum(x[0],y[0])
    lot=np.lcm(x[1],y[1])
    require(np.all(lot>0),'joint lot')
    out={}
    for clean in (False,True):
        keep=(x[2]&y[2]) if clean else np.ones(len(q),bool)
        units=np.where(keep,q-q%lot,0)
        joint=units>0
        early,later=[summarise(legs,2,units,part) for legs in (base,late)]
        for a,b in zip(base[:2],late[:2]):
            require(np.all(a['sell'][joint]==b['sell'][joint]) and
                    np.all(a['x'][joint]==b['x'][joint]),'delayed sale changed')
        require(early['hold']==later['hold'],'unchanged hold')
        row=dict(first=early,delayed=later,lots=halves(keep&(q%lot!=0),part))
        for mode,legs,settings,common in [('base',base,x,early),('late',late,y,later)]:
            v,_,mask=settings
            own=np.where(mask,v,0) if clean else v
            raw=bridge(*legs,own,2)['new']
            lost=halves(raw*~joint,part)
            size=[c-s for c,s in zip(common['new'],halves(raw*joint,part))]
            row[mode]=dict(raw=halves(raw,part),lost=lost,resize=size,
                           excluded=halves((own>0)&~joint,part))
        out['clean' if clean else 'all']=row
    return out


def check(emit):
    [(n,row,journal,folder)]=[r for r in registry(348) if r[0]==348]
    root,pins=trace(row,journal,folder)
    emit('SOURCE',run=root.name,pins=pins,report=row['report_sha256'])
    def load(name):
        return signed(root/name,pins[name])
    with np.load(BytesIO(load('signals.npz')),allow_pickle=False) as data:
        days=data['days'].astype('datetime64[D]')
    require(len(days)==1709 and np.all(days[1:]>days[:-1]) and
            str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30','calendar')
    report=json.loads(load('summary.json'))['scenarios']
    require(set(report)==set(SCENARIOS),'scenarios')
    selected={}
    for mode in SCENARIOS:
        bp=12 if mode=='b12' else 7 if mode in ('b7','joint') else 2
        delay=int(mode in ('joint','late'))
        with np.load(BytesIO(load(mode+'.npz')),allow_pickle=False) as data:
            books={k:data[k] for k in 'TUABC'}
        for k,b in books.items():
            cash,_,_=reconstruct(b,bp,days)
            require(int(cash.sum())==round(report[mode]['arms'][k]['net']*100),'cash')
        for k in 'ABC':
            legs=(books['T'],books['U'],books[k])
            result=audit_group(legs,bp,delay,days,report[mode]['extra'][k]['bridge'])
            emit('CHECKED',mode=mode,key=k,**result)
            if mode in ('base','late'):
                selected[mode,k]=legs
    for k in 'ABC':
        base=selected['base',k]
        part=days[base[0]['day']]>=np.datetime64('2019-01-01')
        emit('DELAY',key=k,**delay_effect(base,selected['late',k],part))
    emit('PASS',books=55,comparisons=33)


if __name__=='__main__':
    target,=sys.argv[1:]
    require(re.fullmatch(r'late348_[0-9]{2}[.]jsonl',target),'output')
    with (HERE/target).open('x') as out:
        def log(event,**fields):
            entry=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(entry,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',question='348 friction and delay, fixed subset across both schedules',code={
            p:sha256((HERE/p).read_bytes()).hexdigest() for p in
            ('audit_late348.py','audit_waiting298.py','audit_exits200.py','audit_marks179.py','audit_reversal.py')})
        try:
            check(log)
        except BaseException as e:
            log('ERROR',error=str(e)[:200])
            raise
