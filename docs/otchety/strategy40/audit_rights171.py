"""Verify logged S3-171 rights using only earlier executions and the stored daily ledger."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np

from audit_trend import HERE, need, saved, signed


def sessions(rights):
    need(rights.ndim==2 and rights.shape[1]==17 and rights.dtype.kind=='b','rights')
    day = rights[::9]
    need(np.array_equal(np.repeat(day,9,axis=0),rights) and day.sum(1).max()<=3,'session')
    return day


def prior_fills(actual,usual,done,main):
    changed = actual!=usual
    executed = (done!=main).reshape(len(changed),9,17).any(1)
    previous = np.vstack([np.zeros((1,17),bool),np.logical_or.accumulate(executed,axis=0)[:-1]])
    need(not (changed & ~previous).any(),'changed right before own prior fill divergence')
    return dict(cells=int(changed.sum()),days=int(changed.any(1).sum()),names=int(changed.any(0).sum()))


def inspect(tag,data,scenario,base):
    rights = data[scenario+'_rights']
    team = sessions(rights)
    main = sessions(data['rights'])
    event = data[scenario+'_events']
    why = data[scenario+'_reasons']
    need(base.shape==main.shape==team.shape==why.shape and event.shape==(len(base),),'shapes')
    need(not ((team[1:]!=team[:-1]).any(1)&~event[1:]).any(),'unauthorized change')
    fills = data[scenario+'_fills']
    need(np.isin(fills,[-1,0,1]).all() and not ((fills>0)&~rights).any(),'executions')
    held = np.cumsum(fills,axis=0)
    need(np.isin(held,[0,1]).all() and held.sum(1).max()<=3,'capacity')
    diff = prior_fills(team,main,fills,data['main_fills'])
    if scenario=='main':
        need(diff['cells']==0,'base')
    # B and E remove a new assignment of H only after an earlier completed position.
    # E uses the whole booked return. Its budget can be verified without intraday prices.
    entered = base & ~np.vstack([np.zeros((1,17),bool),base[:-1]])
    completed = np.maximum.accumulate((fills<0).reshape(-1,9,17).any(1),axis=0)
    eligible = np.zeros_like(base)
    eligible[1:] = completed[:-1] & (held[8::9][:-1]==0)
    need(np.array_equal(why!=0,entered & eligible) and np.isin(why,[0,1,2]).all(),'eligibility')
    allowed = base.copy()
    for i in range(len(base)):
        if event[i]:
            allowed[i,why[i]==2] = False
        elif i:
            allowed[i] = allowed[i-1]
    need(np.array_equal(allowed,team),'grant')
    if tag=='E':
        cash = (data[scenario+'_G']-data[scenario+'_C'])*3/17
        need(cash.shape==base.shape,'cash dates')
        spent = np.zeros(17,int)
        for i,j in zip(*np.nonzero(why)):
            credit = round(math.fsum(cash[:i,j])-.001*spent[j],10)
            need(why[i,j]==(1 if credit>=.001 else 2),'prior balance')
            spent[j] += int(credit>=.001)
    return dict(**diff,granted=int((why==1).sum()),denied=int((why==2).sum()))


def verify(emit):
    folder,_,pins,_,_ = saved(171)
    emit('PINS',books={tag:pins[tag] for tag in 'HBE'})
    def book(tag):
        return np.load(BytesIO(signed(folder/(tag+'.npz'),pins[tag])),allow_pickle=False)
    with book('H') as h:
        base = sessions(h['rights'])
    expected = {'B':('main','entry','exit','both'),'E':('main',)}
    for tag,scenarios in expected.items():
        with book(tag) as data:
            for label in ('main','entry','exit','both'):
                need((label+'_rights' in data)==(label in scenarios),'scenario inventory')
            for label in scenarios:
                emit('VERIFIED',tag=tag,scenario=label,**inspect(tag,data,label,base))


if __name__=='__main__':
    target, = sys.argv[1:]
    need(re.fullmatch(r'rights171_[0-9]{2}\.jsonl',target),'output')
    with (HERE/target).open('x') as out:
        def emit(event,**fields):
            item = dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(item,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
             (Path(__file__).name,'audit_trend.py')})
        try:
            verify(emit)
            emit('PASS')
        except BaseException as e:
            emit('ERROR',description=str(e)[:160])
            raise
