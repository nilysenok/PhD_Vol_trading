"""Audit only the published orders and calendars in S2 358 and 359."""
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


def deadline(number,key,row):
    day=int(row['day'])
    if key=='X':
        return day+4
    moving=key in ('ABC' if number==358 else 'ABCT')
    if moving and row['q']:
        return day+int(row['sell'])//54
    if number==359 and not row['q']:
        if key=='C' or key=='B' and row['status']=='guard':
            return day
        if key=='A' and row['status'] in ('no_budget','sub_lot'):
            return day+4
    return day+8


def prior_indices(d,j,rows):
    # The last earlier appointment for this name is unique even if no purchase followed.
    require(len(rows) and len(d),'empty calendar')
    width=int(d.max())+1
    query=j*width+d
    orders=rows['j'].astype(int)*width+rows['day'].astype(int)
    index=orders.argsort()
    i=np.searchsorted(orders[index],query,side='left')-1
    return np.where((i>=0)&(rows['j'][index[i]]==j),index[i],-1)


def calendar(n,k,book,mask,stream,entry,delay):
    width=4 if k=='X' else 8
    limit=len(stream)
    d,j=np.where(stream)
    known=54*d+entry[d,j]
    previous=prior_indices(d,j,book)
    paid=book['q']>0
    sale=np.where(paid,54*book['day'].astype(int)+book['sell'],-1)
    end=np.array([deadline(n,k,r) for r in book])
    require(np.array_equal(sale,book['sold_at']) and np.array_equal(end,book['release'])
            and np.all(sale//54<=end),'book release')
    pday=np.where(previous<0,-1,book['day'][previous])
    psale=np.where(previous<0,-1,sale[previous])
    pend=np.where(previous<0,-1,end[previous])
    occupied=psale>=known
    # Until a sale is observed, a scheduled earlier release cannot shorten the block.
    last=np.where(occupied,pday+width,pend)
    reason=np.select([d+width>=limit,d>last,occupied,psale<0],[2,1,3,5],default=4)
    chosen=reason==1
    require(np.array_equal(book['day'],d[chosen]) and np.array_equal(book['j'],j[chosen]),
            'eligible order sequence')
    for name,value in [('known_at',known),('previous_at',psale),('prev_release',pend)]:
        require(np.array_equal(book[name],value[chosen]),'book '+name)
    require(np.array_equal(book['buy'][paid],known[chosen][paid]%54+delay)
            and np.all(psale[chosen]//54<d[chosen]),'execution day or hour')
    for name,value,missing in [('accepted',chosen,False),('known_at',known,-1),('last',last,-1),
                               ('previous',pday,-1),('reason',reason,0)]:
        saved=mask[k+'_'+name]
        require(saved.shape==stream.shape and np.all(saved[~stream]==missing)
                and np.array_equal(saved[d,j],value),'mask '+name)
    return dict(blocked=np.bincount(reason,minlength=6).tolist(),fills=int(paid.sum()))


def loss_check(cash,late):
    """Fixed calendar. Remove three largest daily differences, then the best remaining name."""
    daily=cash.sum(axis=1)
    drop=np.argsort(-daily,kind='stable')[:3]
    kept=cash.copy()
    kept[drop]=0
    winner=int(kept.sum(axis=0).argmax())
    kept[:,winner]=0
    return dict(days=drop.tolist(),stock=winner,cents=halves(kept.sum(axis=1),late))


def compare(a,b,mask,key,ref,late,cash,report):
    def filled(rows):
        return {(int(r['day']),int(r['j'])):r for r in rows if r['q']}
    left,right=filled(a),filled(b)
    common=sorted(left.keys()&right.keys())
    missed=sorted(right.keys()-left.keys())
    extra=sorted(left.keys()-right.keys())
    for i in common:
        require(all(left[i][f]==right[i][f] for f in ('buy','sell','o','x')),'common schedule')
    def summarize(items,amount):
        return [[len(side),sum(amount(i) for i in side)] for side in
                [[i for i in items if late[i[0]]==second] for second in (False,True)]]
    def delta(i):
        return int(left[i]['net'])-int(right[i]['net'])
    def gain(i):
        return int(left[i]['net'])
    def loss(i):
        return int(right[i]['net'])
    counts=[summarize(extra,gain),summarize(common,delta),summarize(missed,loss)]
    for i,row in enumerate(counts):
        for h,(n,payment) in enumerate(row):
            require(n==report['flow'][h][i] and payment==round(report['amount'][h][i]*100),'flow')
    reasons=mask[ref+'_reason']
    parts={str(r):summarize([i for i in extra if reasons[i]==r],gain) for r in (1,3,4,5)}
    require(sum(v[0] for rows in parts.values() for v in rows)==len(extra),'extra reasons')
    direct=[]
    by_day=[{(int(r['day']),int(r['j'])):r for r in side} for side in (a,b)]
    for i in extra:
        if reasons[i]!=5:
            continue
        prior=int(mask[ref+'_previous'][i])
        if prior!=int(mask[key+'_previous'][i]):
            continue
        x,y=[side[prior,i[1]] for side in by_day]
        if not x['q'] and not y['q'] and x['status']==y['status'] and x['release']<i[0]<=y['release']:
            direct.append(i)
    result=halves(cash.sum(axis=1),late)
    require(sum(result)==sum(v[1] for v in counts[0]+counts[1])-sum(v[1] for v in counts[2]),
            'cash conservation')
    return dict(extra=counts[0],common=counts[1],lost=counts[2],added_by_reason=parts,
                same_refusal=summarize(direct,gain),
                financial=result,without=loss_check(cash,late))


def audit(log):
    copies={}
    for n,row,journal,folder in registry(359):
        if n<358:
            continue
        root,pins=trace(row,journal,folder)
        log('SOURCE',n=n,run=root.name,pins=pins,report=row['report_sha256'])
        def read(name):
            return signed(root/name,pins[name])
        keys='ABCTUVX' if n==358 else 'ABCTUX'
        with np.load(BytesIO(read('signals.npz')),allow_pickle=False) as data:
            days=data['days'].astype('datetime64[D]')
            stream=data['Xsignal']
            entry=data['Xentry'].astype(int)
            require(all(np.array_equal(data[k+f],data['X'+f]) for k in keys
                        for f in ('signal','entry','accept')),'same source')
        require(stream.dtype==bool and stream.shape==(1709,17) and len(days)==1709
                and str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30'
                and np.all(days[1:]>days[:-1]) and np.isin(entry[stream],range(10,44,3)).all(),
                'calendar')
        require(all((np.diff(np.flatnonzero(c))>=5).all() for c in stream.T),'source repeat')
        current=sha256(days.tobytes()+stream.tobytes()+entry.tobytes()).hexdigest()
        if n==358:
            prefix=current
        require(current==prefix,'input changed')
        late=days>=np.datetime64('2019-01-01')
        reviews=json.loads(read('summary.json'))['scenarios']
        require(set(reviews)==set(SCENARIOS),'scenarios')
        for mode in SCENARIOS:
            delay=int(mode in ('joint','late'))
            bp=12 if mode=='b12' else 7 if mode in ('b7','joint') else 2
            with np.load(BytesIO(read(mode+'.npz')),allow_pickle=False) as data:
                books={k:data[k] for k in keys}
            with np.load(BytesIO(read('calendar_'+mode+'.npz')),allow_pickle=False) as data:
                masks={k:data[k] for k in data.files}
            proof,cash,out={},{},{}
            for k,b in books.items():
                proof[k]=calendar(n,k,b,masks,stream,entry,delay)
                cash[k],_,_=reconstruct(b,bp,days)
                require(round(reviews[mode]['arms'][k]['net']*100)==int(cash[k].sum()),'settlement')
                require(proof[k]['blocked'][1:]==reviews[mode]['extra'][k]['blocked'][1:],'counts')
            for first,second in [('A','T'),('T','U'),('X','X')]:
                if n==358:
                    copies[mode,first]=books[first].copy()
                else:
                    old,new=copies[mode,first],books[second]
                    require(old.dtype==new.dtype and old.tobytes()==new.tobytes(),'cross-round book')
            for k,v in zip('ABC','TUV' if n==358 else 'TTT'):
                out[k]=compare(books[k],books[v],masks,k,v,late,cash[k]-cash[v],reviews[mode]['extra'][k])
            log('MATCH',n=n,mode=mode,source=current,orders=proof,pairs=out)
    log('PASS',books=143,comparisons=66,reused=33)


def run(name):
    require(re.fullmatch('queue359_[0-9]{2}[.]jsonl',name),'scope')
    with (HERE/name).open('x') as out:
        def log(event,**fields):
            entry=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(entry,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',question='S2 358-359 calendar decisions, cash and identical controls',
            code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
            ('audit_queue359.py','audit_waiting298.py','audit_exits200.py','audit_marks179.py','audit_reversal.py')})
        try:
            audit(log)
        except BaseException as e:
            log('ERROR',error=str(e)[:200])
            raise


if __name__=='__main__':
    run(sys.argv[1])
