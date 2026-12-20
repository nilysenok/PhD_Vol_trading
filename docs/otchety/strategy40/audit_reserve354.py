"""Audit S2 lost short-calendar orders without reoptimizing entries or allocating funds."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
import re
import sys

import numpy as np

from audit_exits200 import SCENARIOS
from audit_marks179 import reconstruct
from audit_reversal import HERE, registry, require, signed, trace
from audit_waiting298 import halves

PROFILES={354:(46,1,6),355:(2,4,8)}
MODES={354:'TABCUX',355:'TABCUVX'}
CAUSES=('held','sold','empty','end')


def keys(book):
    found={(int(r['day']),int(r['j'])):i for i,r in enumerate(book)}
    require(len(found)==len(book),'duplicate stock and date')
    return found


def calendar(x,t,long,length):
    """Derive the long-calendar subset from X. The terminal boundary takes priority."""
    chosen=keys(t)
    fast=keys(x)
    prior={}
    accepted=[]
    removed=[]
    for d,j in sorted(fast):
        i=fast[d,j]
        if d+long>=length:
            removed.append((i,None))
        elif j in prior and prior[j][0]+long>=d:
            removed.append((i,prior[j][1]))
        else:
            require((d,j) in chosen,'missing eligible order')
            prior[j]=(d,chosen[d,j])
            accepted.append((d,j))
    require(set(accepted)==set(chosen),'ineligible order')
    return np.array([fast[k] for k in chosen],dtype=np.int64),removed


def flags(x,b,removed,slot):
    categories={k:np.zeros(len(x),bool) for k in CAUSES}
    for i,prev in removed:
        if prev is None:
            reason='end'
        else:
            start=int(b['day'][prev])
            sale=int(b['sell'][prev])
            d=int(x['day'][i])
            require(b['j'][prev]==x['j'][i] and start<d<=b['release'][prev],'reservation')
            # Only openings already observed before submitting this new order count as sold.
            reason='empty' if not b['q'][prev] else (
                'sold' if (start+sale//54,sale%54)<(d,slot) else 'held')
        categories[reason][i]=True
    return categories


def check_parts(parts,declared):
    names={'held':'held','sold':'closed','empty':'empty','end':'edge'}
    require(set(declared)==set(names.values()),'category labels')
    for k,target in names.items():
        rows=declared[target]
        require([r[0] for r in rows]==parts[k]['buys'] and
                [round(100*r[1]) for r in rows]==parts[k]['cents'],'category split')


def report(rows,books,days,profile,delay):
    slot,short,long=profile
    t,u,x=(books[k] for k in 'TUX')
    for k,b in books.items():
        horizon=short if k=='X' else long
        filled=b['q']>0
        require(np.array_equal(b['release'],b['day'].astype(np.int64)+horizon)
                and np.all(b['buy'][filled]==slot+delay),'entry and reservation')
        if slot==2:
            require(np.array_equal(b['nday'],b['day'].astype(np.int64)-1),'prior night')
        if k!='X':
            require(all(np.array_equal(b[col],t[col]) for col in ('day','j','q','debit','buy')),
                    'same initial purchase')
            require(np.all(b['sell'][filled]>=t['sell'][filled]) and
                    np.all(b['sell'][filled]<=u['sell'][filled]),'range of sales')
    ix,omitted=calendar(x,t,long,len(days))
    p=days[x['day']]>=np.datetime64('2019-01-01')
    late=p[ix]
    both=(x['q'][ix]>0)&(t['q']>0)
    require(all(np.array_equal(t[k][both],x[k][ix][both]) for k in ('buy','sell','o','x')),
            'common short prices')
    base=t['net']-x['net'][ix]
    size=halves(base*both,late)
    fill=halves(base*~both,late)
    out={}
    for k in books:
        if k=='X':
            continue
        b=books[k]
        categories=flags(x,b,omitted,slot)
        combined=sum(categories.values())
        mask=np.ones(len(x),bool)
        mask[ix]=False
        require(np.array_equal(combined,mask),'exclusive categories')
        parts={key:dict(orders=halves(condition,p),buys=halves(condition&(x['q']>0),p),
                        cents=halves(condition*x['net'],p)) for key,condition in categories.items()}
        check_parts(parts,rows['extra'][k]['omitted_at_order'])
        missing=halves(x['net']*mask,p)
        delta=halves(b['net']-t['net'],late)
        net=np.subtract(halves(b['net'],late),halves(x['net'],p))
        require(np.array_equal(np.add(size,fill)+delta-missing,net),'net decomposition')
        out[k]=dict(omitted=parts,extended=halves((b['q']>0)&(b['sell']>t['sell']),late),
                    increment=delta,net_vs_x=net.tolist())
    declared=rows['extra']['T']['missed']
    require(halves(mask&(x['q']>0),p)==[r[0] for r in declared]
            and missing==[round(100*r[1]) for r in declared],'omitted purchases')
    return dict(cases=out,missed=missing,size=size,fill=fill,
                common=halves(both,late),different=halves((t['q']>0)!=(x['q'][ix]>0),late))


def audit(n,log):
    [(num,row,journal,folder)]=[r for r in registry(n) if r[0]==n]
    root,pins=trace(row,journal,folder)
    log('SOURCE',run=root.name,pins=pins,report=row['report_sha256'])
    def load(name):
        return signed(root/name,pins[name])
    with np.load(BytesIO(load('signals.npz')),allow_pickle=False) as data:
        days=data['days'].astype('datetime64[D]')
    require(len(days)==1709 and np.all(days[1:]>days[:-1]) and
            str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30','calendar')
    details=json.loads(load('summary.json'))['scenarios']
    require(set(details)==set(SCENARIOS),'scenarios')
    for mode in SCENARIOS:
        bp=12 if mode=='b12' else 7 if mode in ('b7','joint') else 2
        delay=int(mode in ('joint','late'))
        with np.load(BytesIO(load(mode+'.npz')),allow_pickle=False) as data:
            books={k:data[k] for k in MODES[n]}
        pnl={}
        for k,b in books.items():
            cash,_,_=reconstruct(b,bp,days)
            require(int(cash.sum())==round(details[mode]['arms'][k]['net']*100),'cash')
            pnl[k]=cash.sum(axis=1)
        result=report(details[mode],books,days,PROFILES[n],delay)
        for k,r in result['cases'].items():
            pay=halves(pnl[k]-pnl['X'],days>=np.datetime64('2019-01-01'))
            require(sum(pay)==sum(r['net_vs_x']),'calendar')
            if k in 'ABC':
                require(pay==[round(100*v) for v in details[mode]['extra'][k]['frequent']],
                        'financial dates')
            r['financial']=pay
        log('VERIFIED',mode=mode,**result)
    log('PASS',books=len(MODES[n])*len(SCENARIOS))


def run(n,filename):
    require(n in PROFILES and re.fullmatch(r'reserve'+str(n)+r'_[0-9]{2}[.]jsonl',filename),'scope')
    with (HERE/filename).open('x') as out:
        def log(event,**fields):
            entry=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(entry,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',question='S2 short calendar omissions and cash after exit',profile=PROFILES[n],
            number=n,code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
            ('audit_reserve354.py','audit_waiting298.py','audit_exits200.py','audit_marks179.py','audit_reversal.py')})
        try:
            audit(n,log)
        except BaseException as e:
            log('ERROR',error=str(e)[:200])
            raise


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
