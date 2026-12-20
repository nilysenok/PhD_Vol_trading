"""Audit S2 282–285 on shared executions. Use only signed development receipts."""
from datetime import datetime, timezone
from functools import lru_cache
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

PIN='5747af3823f6b1be5eb4570c46ee92b328264c205670e729549880a7d7ed437a'
CLASSES={282:'ABCD',283:'ABCD',284:'ABCD',285:'ABCDT'}


def due_slots(k,entry,buy,delay):
    """Permitted nominal sale slots. The actual sale may follow on the same day."""
    if k=='282A':
        return {buy+6}
    if k=='282B':
        return {51+delay}
    if k=='282C':
        return {56+delay,224}
    if k=='283A':
        return {54+entry-3}
    if k=='283B':
        return {54+entry}
    if k=='283C':
        return {54+entry,62}
    if k in ('283D','285T'):
        return {62}
    if k in ('284A','284B','284C'):
        return {54*n+46+delay for n in range(4)}|{224}
    if k=='285B':
        return {54*n+buy for n in range(1,4)}|{62,224}
    if k in ('285A','285C'):
        return {62,224}
    require(k in ('282D','284D','285D'),'unknown book')
    return {224}


def validate(k,entry,row,delay):
    buy,due,sold=(int(row[f]) for f in ('buy','due','sell'))
    require(entry in range(10,44,3) and buy==entry+delay,'entry')
    if not row['q']:
        require(sold==-1 and due==row['early_due']==row['net']==0 and not row['early_miss'],'no purchase')
        return
    require(buy<due<=sold and sold//54==due//54 and sold%54<=52,'deadline')
    order=int(row['early_due'])
    possible=due_slots(k,entry,buy,delay)
    if row['early_miss']:
        require(0<order<54 and order in possible and due==224,'early fallback')
    else:
        require(due in possible and order==(due if due<54 else 0),'sale schedule')


def parts(values,first):
    return [int(values[mask].sum()) for mask in (first,~first)]


def compare(books,days,bp):
    """Hold quantity constant within each opportunity, including zero across missing fills."""
    anchor=books['285D']
    qty=np.minimum.reduce([b['q'] for b in books.values()])
    selected=qty>0
    first=days[anchor['day']]<np.datetime64('2019-01-01')
    amounts={}
    @lru_cache(maxsize=None)
    def value(price,q,side):
        amount,fee=payment(price,int(q),side*bp)
        return amount+side*fee
    prices={}
    for name,b in books.items():
        for key in ('day','j','buy','lot'):
            require(np.array_equal(b[key],anchor[key]),'unaligned '+key)
        require(np.array_equal(b['o'][selected],anchor['o'][selected]),'buy prices')
        net=np.zeros(len(qty),dtype=np.int64)
        for i in np.flatnonzero(selected):
            q=qty[i]
            row=b[i]
            token=(i,int(row['sell']))
            require(prices.setdefault(token,row['x'])==row['x'],'sale price disagreement')
            require(q%row['lot']==0,'fractional lot')
            net[i]=value(row['x'],q,-1)-value(row['o'],q,1)
            if q==row['q']:
                require(row['net']==net[i],'same size cash')
        size=np.where(selected,b['net']-net,0)
        skipped=np.where(selected,0,b['net'])
        require(np.array_equal(net+size+skipped,b['net']),'unallocated money')
        amounts[name]=dict(common=parts(net,first),scale=parts(size,first),outside=parts(skipped,first),
                           actual=parts(b['net'],first),resized=int(((b['q']>qty)&selected).sum()),
                           missing=int((b['q']==0).sum()))
    for ref,other in [('285D','282D'),('285D','284D'),('285T','283D')]:
        require(np.array_equal(books[ref]['sell'][selected],books[other]['sell'][selected])
                and amounts[ref]['common']==amounts[other]['common'],'equivalent exit')
    return dict(orders=len(qty),common=parts(selected,first),amounts=amounts)


def audit(emit):
    prior=list(map(json.loads,signed(HERE/'reversal287_01.jsonl',PIN).splitlines()))
    require(prior[-1]['event']=='PASS' and prior[-1]['tests']==693,'previous receipt')
    totals={r['key']:r['results'] for r in prior if r['event']=='CHECKED'}
    sources={}
    calendar=None
    for n,item,journal,folder in registry(285):
        if n not in CLASSES:
            continue
        root,pins=trace(item,journal,folder)
        emit('SOURCE',number=n,run=root.name,pins=pins)
        with np.load(BytesIO(signed(root/'signals.npz',pins['signals.npz'])),allow_pickle=False) as signals:
            days=signals['days'].astype('datetime64[D]')
            require(len(days)==1709 and np.all(days[1:]>days[:-1]) and
                    str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30','calendar')
            if calendar is not None:
                require(np.array_equal(days,calendar),'changed calendar')
            calendar=days
            entries=signals['Aentry']
            for k in CLASSES[n]:
                require(np.array_equal(entries,signals[k+'entry']) and
                        (signals[k+'anchor']==224).all(),'reservation')
        report=json.loads(signed(root/'summary.json',pins['summary.json']))
        require(set(report['scenarios'])==set(SCENARIOS),'case coverage')
        sources[n]=(root,pins,entries,report)
    count=0
    for mode in SCENARIOS:
        bp=12 if mode=='b12' else 7 if mode in ('b7','joint') else 2
        delay=int(mode in ('late','joint'))
        books={}
        for n,(root,pins,entries,report) in sources.items():
            name=mode+'.npz'
            with np.load(BytesIO(signed(root/name,pins[name])),allow_pickle=False) as raw:
                require(set(raw.files)==set(CLASSES[n]),'unexpected books')
                anchor=raw['D']
                for tag in CLASSES[n]:
                    key=str(n)+tag
                    b=books[key]=raw[tag]
                    for field in ('day','j','buy','lot','q','debit','o'):
                        require(np.array_equal(anchor[field],b[field]),'different purchase')
                    for row in b:
                        validate(key,int(entries[row['day'],row['j']]),row,delay)
                    cash,active,fills=reconstruct(b,bp,calendar)
                    reported=report['scenarios'][mode]['arms'][tag]
                    require(int(cash.sum())==round(reported['net']*100),'cash')
                    if tag in 'ABC' and mode in ('base','late','b7','joint'):
                        require(totals[key][mode]['cents']==cash.sum(),'prior cash')
                    delayed=int(((b['q']>0)&(b['sell']>b['due'])).sum())
                    require(delayed==reported['missed_deadline'],'late sale')
                    emit('BOOK',mode=mode,key=key,buys=len(fills),delayed=delayed,
                         same=int(((b['q']>0)&(b['sell']<54)).sum()),days=int(active.sum()),net=int(cash.sum()))
                    count+=1
        emit('MATCH',mode=mode,**compare(books,calendar,bp))
    require(count==187,'coverage')
    return count


if __name__=='__main__':
    target,=sys.argv[1:]
    require(re.fullmatch(r'sales285_[0-9]{2}\.jsonl',target),'output')
    with (HERE/target).open('x') as out:
        def log(event,**fields):
            item=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(item,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',prior=PIN,code={p:sha256((HERE/p).read_bytes()).hexdigest()
            for p in ('audit_sales285.py','audit_exits200.py','audit_marks179.py','audit_reversal.py')})
        try:
            log('PASS',books=audit(log))
        except BaseException as e:
            log('ERROR',error=str(e)[:200])
            raise
