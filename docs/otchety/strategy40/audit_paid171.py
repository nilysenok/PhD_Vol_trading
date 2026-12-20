"""Bound payout-dependent E decisions using the signed 130 and 171 receipts only."""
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


def bounds(credit,low,high):
    need(math.isfinite(credit) and 0<=low<=high and math.isfinite(high),'range')
    if round(credit,10)<.001:
        return 'denied'
    if round(credit-high-1e-10,10)>=.001:
        return 'kept'
    if round(credit-low+1e-10,10)<.001:
        return 'lost'
    return 'unresolved'


def sensitivity(data,low,high):
    why = data['main_reasons']
    raw = (data['main_G']-data['main_C'])*3/17
    need(why.shape==raw.shape==low.shape==high.shape,'columns')
    summary = dict(denied=0,kept=0,lost=0,unresolved=0)
    budget = np.zeros(17,int)
    touched = set()
    for day,j in zip(*np.nonzero(why)):
        credit = math.fsum(raw[:day,j])-.001*int(budget[j])
        need(why[day,j]==(1 if round(credit,10)>=.001 else 2),'original E')
        lo,hi = math.fsum(low[:day,j]),math.fsum(high[:day,j])
        summary[bounds(credit,lo,hi)]+=1
        if hi>0:
            touched.add(j)
        budget[j]+=int(why[day,j]==1)
    return dict(**summary,touched_names=len(touched))


def verify(emit):
    def books(n,keys):
        source,_,pins,_,panel = saved(n)
        need(panel['last']=='2021-12-30','cutoff')
        emit('PINS',n=n,days=panel['dates'],pins={key:pins[key] for key in keys})
        def book(tag):
            return np.load(BytesIO(signed(source/(tag+'.npz'),pins[tag])),allow_pickle=False)
        return book,panel['dates']

    original,n = books(130,'A')
    with original('A') as a:
        paid,known = a['main_paid'],a['main_known']
    need(paid.shape==known.shape==(n*9,17) and np.all((0<=known)&(known<=paid+1e-12)),'paid')
    uncertain = paid-known>1e-12
    emit('PANEL',total=int((paid>0).sum()),any_known=int((known>0).sum()),
         partial=int((uncertain&(known>0)).sum()),unknown=int(uncertain.sum()),
         development=int(uncertain[-1765*9:].sum()))
    archive,m = books(171,'BCDEF')
    need(n==m,'sessions')
    for key in 'BCDEF':
        with archive(key) as data:
            held = data['main_held']
            need(held.shape==paid.shape and np.isin(held,[0,1]).all(),'holdings')
            prior = np.vstack([np.zeros((1,17),bool),held[:-1].astype(bool)])
            recipients = (prior&(paid>0)).reshape(n,9,17).sum(1)
            affected = (prior&uncertain).reshape(n,9,17).sum(1)
            only = (prior&(known==0)&uncertain).reshape(n,9,17).sum(1)
            gross = np.zeros(n)
            gross[-1765:] = data['payout']*3
            need(np.isfinite(gross).all() and (gross>=0).all() and
                 np.array_equal(gross>0,recipients.sum(1)>0),'event alignment')
            # Bound a single name by the entire date. It equals the total only for
            # a single payment to a held position with no validated component.
            low = (only>0)*(recipients.sum(1)==1)[:,None]*gross[:,None]
            high = (affected>0)*gross[:,None]
            impact = sensitivity(data,low,high) if key=='E' else None
            emit('CHECKED',key=key,receipts=int(recipients.sum()),uncertain=int(affected.sum()),
                 affected_days=int((affected.sum(1)>0).sum()),single=int((low>0).sum()),E=impact)


if __name__=='__main__':
    target, = sys.argv[1:]
    need(re.fullmatch(r'paid171_[0-9]{2}\.jsonl',target),'output')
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
