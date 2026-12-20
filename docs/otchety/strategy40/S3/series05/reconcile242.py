"""Audit only signed order, fill, state and rights arrays. Do not start a trading workflow."""
import hashlib
import json
import os
import sys
from pathlib import Path
from datetime import datetime,timezone
import numpy as np


HERE = Path(__file__).resolve().parent


def identify(orders,fills,rights,state,lag):
    held = np.cumsum(fills,axis=0)
    assert np.isin(held,[0,1]).all() and (held.sum(1)<=3).all()
    assert orders.shape==fills.shape==state.shape==rights.shape
    assert np.isin(orders,[-1,0,1]).all() and np.isin(fills,[-1,0,1]).all()
    events = []
    for t,j in np.argwhere(orders>0):
        due = t+lag+int(t%9!=8)
        assert state[t,j] and rights[t,j]
        kind,when = 'edge',len(orders)
        for u in range(t+1,min(due+1,len(orders))):
            if u%9==0:
                if not state[u-1,j]:
                    kind,when = 'signal',u-1
                    break
                if (rights[u]!=rights[u-1]).any():
                    kind,when = 'rolled',u
                    break
            if u==due:
                assert rights[u,j]
                when = u
                if fills[u,j]==1:
                    kind = 'filled'
                elif held[u].sum()<3 or (fills[u,j+1:]>0).any():
                    kind = 'expired'
                elif orders[u,j]!=0 or state[u,j]!=state[u-1,j]:
                    kind = 'denied'
                else:
                    kind = 'unknown'
                break
            if u%9 and not state[u-1,j]:
                kind,when = 'signal',u-1
                break
        events.append((kind,int(t),int(j),int(due),int(when)))
    assigned = np.zeros_like(held)
    for reason,t,j,due,when in events:
        if reason=='filled':
            assigned[when,j]+=1
    assert np.array_equal(assigned,fills>0)
    return events


def account(n):
    from tables5 import table,load
    timing = dict(main=1,entry=2,exit=1,both=2)
    x = load(n,fields=['state']+[k+'_'+v for k in timing for v in ('orders','fills','rights')])
    rows = []
    skipped = {}
    kinds = ['filled','rolled','signal','expired','denied','unknown','edge']
    for name in 'ABCDEFGIJ':
        b = x[name]
        for key,lag in timing.items():
            if key+'_orders' not in b:
                continue
            events = identify(*(b[key+'_'+v] for v in ('orders','fills','rights')),b['state'],lag)
            skipped[name+'_'+key] = [e for e in events if e[0]!='filled']
            counts = [sum(e[0]==r for e in events) for r in kinds]
            assert sum(counts)==len(events)
            rows.append([name,key,len(events),*counts])
    assert len(rows)==18
    heading = ['Имя','Срок','Подано','Куплено','Набор','Сигнал',
               'Цена','Занято','Неясно','Край']
    return dict(rows=rows,unfilled=skipped,table=table(heading,rows))


def run(out):
    def record(event,**values):
        payload = dict(event=event,utc=datetime.now(timezone.utc).isoformat(),**values)
        print(json.dumps(payload,ensure_ascii=False),file=out,flush=True)
        if out is not sys.stdout:
            os.fsync(out.fileno())
    sources = ['reconcile242.py','METHOD242.md','test_s3_reconcile242.py','log242.jsonl',
               'out242.json','tables5.py','../series04/read4.py','flow5.py','combo5.py',
               'queue5.py','ticket5.py','../series04/tickets217.py','../author70.py','../peer70.py']
    pins = {k:hashlib.sha256((HERE/k).read_bytes()).hexdigest() for k in sources}
    record('START',check='242 signed orders only',files=pins)
    try:
        record('COMPLETE',**account(242))
    except BaseException as ex:
        record('STOP',message=str(ex),error=type(ex).__name__)
        raise


if __name__=='__main__':
    if '--write' in sys.argv:
        with (HERE/'logQUEUE242.jsonl').open('x') as out:
            run(out)
    else:
        run(sys.stdout)
