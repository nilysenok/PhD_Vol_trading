"""Compare booked intervals of S2 220B and 257A, without recalculating any signals."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from audit_cuts217 import CASES, purchases
from audit_reversal import HERE, ledger, registry, require, signed, trace

PIN = '222fbe112d6274e62858e3fbf5fcad2d0ce36a4f7e17be605728b4e1a012986e'
ARMS = {220:'B',236:'A',238:'B',257:'A'}


def intervals(book):
    """Use actual purchase and sale slots on the same calendar. End is exclusive."""
    rows = []
    for r in book[book['q']>0]:
        zero = 54*int(r['day'])
        rows.append((int(r['j']),zero+int(r['buy']),zero+int(r['sell']),int(r['net'])))
    require(all(b<e for _,b,e,_ in rows),'nonpositive holding')
    return rows


def match(first,second):
    left,right=set(),set()
    pairs=edges=same_exits=0
    for i,(j,b,e,_) in enumerate(first):
        for k,(jj,bb,ee,_) in enumerate(second):
            if j!=jj:
                continue
            if max(b,bb)<min(e,ee):
                left.add(i)
                right.add(k)
                pairs+=1
                same_exits+=int(e==ee)
            elif max(b,bb)==min(e,ee):
                edges+=1

    def split(book,used):
        money=sum(book[i][3] for i in used)
        total=sum(r[3] for r in book)
        return dict(all=len(book),shared=len(used),shared_cents=money,other_cents=total-money)
    return dict(pairs=pairs,touching=edges,same_exits=same_exits,
                left=split(first,left),right=split(second,right))


def audit(log):
    rows = list(map(json.loads,signed(HERE/'cuts257_01.jsonl',PIN).splitlines()))
    leaders, = [r for r in rows if r['event']=='COHORT' and tuple(r['modes'])==CASES
                and r['field']=='stock']
    require(rows[-1]['event']=='PASS' and leaders['also_vs_control']==['220B','257A'],'selection')
    refs = {(r['key'],r['mode']):r for r in rows if r['event']=='DETAIL'}
    inputs={}
    dates=None
    for n,row,journal,source in registry(257):
        if n not in ARMS:
            continue
        folder,pins=trace(row,journal,source)
        log('SOURCE',n=n,id=folder.name,arm=ARMS[n],pins=pins)
        inputs[n]=folder,pins
        with np.load(BytesIO(signed(folder/'signals.npz',pins['signals.npz'])),allow_pickle=False) as data:
            days=data['days'].astype('datetime64[D]')
        require(len(days)==1709 and np.all(days[1:]>days[:-1]) and
                str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30','dates')
        require(dates is None or np.array_equal(days,dates),'aligned sessions')
        dates=days
    require(set(inputs)==set(ARMS),'inputs')
    for mode in CASES:
        blocks={}
        orders={}
        for n,(folder,pins) in inputs.items():
            name=mode+'.npz'
            with np.load(BytesIO(signed(folder/name,pins[name])),allow_pickle=False) as data:
                book=data[ARMS[n]]
            net,active=ledger(book,len(dates))
            expected=refs[str(n)+ARMS[n],mode]
            require(sha256(net.tobytes()+active.tobytes()).hexdigest()==expected['signature']
                    and int(net.sum())==expected['own']['cents'],'settlement')
            orders[n]=purchases(book)
            blocks[n]=intervals(book),active
        union=orders[236]|orders[238]
        if mode=='base':
            require(orders[257]==union and len(union)==111 and len(orders[236]&orders[238])==19,
                    'morning union')
        a,x=blocks[220]
        b,y=blocks[257]
        log('OVERLAP',mode=mode,union_missing=len(union-orders[257]),extra=len(orders[257]-union),
            shared_order=len(orders[220]&orders[257]),active=[int(x.sum()),int(y.sum())],
            same_stock_sessions=int((x&y).sum()),any_sessions=int((x.any(1)&y.any(1)).sum()),
            **match(a,b))


if __name__=='__main__':
    target,=sys.argv[1:]
    require(re.fullmatch('overlap257_[0-9]{2}[.]jsonl',target),'target')
    with (HERE/target).open('x') as f:
        def emit(event,**fields):
            stamp=datetime.now(timezone.utc).isoformat()
            print(json.dumps(dict(event=event,calls=0,utc=stamp,**fields),sort_keys=True),file=f,flush=True)
            os.fsync(f.fileno())
        emit('START',prior=PIN,cases=CASES,code={p:sha256((HERE/p).read_bytes()).hexdigest()
             for p in (Path(__file__).name,'audit_cuts217.py','audit_reversal.py')})
        try:
            audit(emit)
            emit('PASS')
        except BaseException as e:
            emit('ERROR',description=str(e)[:200])
            raise
