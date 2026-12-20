"""Separate holding effects for the closed S2-332 cohort. No new portfolio construction."""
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

KEYS = 'TAUX'


def separate(t,a,u,x,late,late_x):
    for b in (a,u):
        require(all(np.array_equal(t[field],b[field]) for field in
                    ('day','j','buy','q','debit','nday')),'input schedule')
    filled = t['q']>0
    tagged = t['nday']>=0
    require(not np.any(tagged&~filled) and
            np.all(((t['nday']-t['day'])[tagged]>=0)&((t['nday']-t['day'])[tagged]<=3)),
            'N after fill')
    for b,h in ((t,4),(u,8),(x,4)):
        require(np.all(b['sell'][b['q']>0]//54==h),'fixed horizon')
    extend = filled & (a['sell']>t['sell'])
    require(np.all(tagged[extend]) and
            np.all(a['sell'][extend]//54==(5+a['nday']-a['day'])[extend]),'extension')
    require(np.all((a['sell']<=u['sell'])[filled]) and
            np.all((a['sell']==t['sell'])[filled&~extend]) and
            np.all((a['net']==t['net'])[filled&~extend]),'holding order')
    def keyset(book):
        return {(int(row['day']),int(row['j'])):i for i,row in enumerate(book)}
    short,long=keyset(x),keyset(t)
    require(len(short)==len(x) and len(long)==len(t) and long.keys()<=short.keys(),'reserve subset')
    ix=np.array([short[key] for key in long])
    excluded=np.ones(len(x),dtype=bool)
    excluded[ix]=False
    require(np.array_equal(late,late_x[ix]) and np.array_equal(filled,x['q'][ix]>0)
            and all(np.array_equal(t[k][filled],x[k][ix][filled]) for k in ('o','buy','x','sell')),
            'matching short schedules')
    result={}
    for name,pick in [('extended',extend),('other_N',tagged&~extend),('no_N',filled&~tagged)]:
        def split(values):
            return halves(values[pick],late[pick])
        result[name]=dict(buys=halves(pick,late),a_t=split(a['net']-t['net']),
                          u_a=split(u['net']-a['net']),u_t=split(u['net']-t['net']),
                          u_nights=split((u['sell']//54-4)*t['debit']),
                          a_nights=split((a['sell']//54-4)*t['debit']))
    for k,b,c in [('a_t',a,t),('u_a',u,a),('u_t',u,t)]:
        require(np.array_equal(sum(np.array(row[k]) for row in result.values()),
                               halves(b['net']-c['net'],late)),'part attribution')
    bridge=dict(missed=halves(x['net']*excluded,late_x),
                skipped=halves((x['q']>0)&excluded,late_x),
                size=halves(t['net']-x['net'][ix],late),
                a_x=np.subtract(halves(a['net'],late),halves(x['net'],late_x)).tolist())
    require(np.array_equal(np.array(bridge['size'])-bridge['missed']+result['extended']['a_t'],
                           bridge['a_x']),'net vs short calendar')
    return dict(parts=result,bridge=bridge)


def audit(log):
    [(n,row,journal,folder)] = [r for r in registry(332) if r[0]==332]
    root,pins = trace(row,journal,folder)
    log('SOURCE',run=root.name,pins=pins,report=row['report_sha256'])
    with np.load(BytesIO(signed(root/'signals.npz',pins['signals.npz'])),allow_pickle=False) as signals:
        days = signals['days'].astype('datetime64[D]')
    require(len(days)==1709 and np.all(days[1:]>days[:-1]) and
            str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30','calendar')
    report = json.loads(signed(root/'summary.json',pins['summary.json']))['scenarios']
    require(set(report)==set(SCENARIOS),'scenario coverage')
    groups = {}
    for mode in SCENARIOS:
        bp = 12 if mode=='b12' else 7 if mode in ('b7','joint') else 2
        name = mode+'.npz'
        with np.load(BytesIO(signed(root/name,pins[name])),allow_pickle=False) as raw:
            books = [raw[k] for k in KEYS]
        for k,b in zip(KEYS,books):
            cash,_,_=reconstruct(b,bp,days)
            require(int(cash.sum())==round(report[mode]['arms'][k]['net']*100),'portfolio settlement')
        late=[days[b['day']]>=np.datetime64('2019-01-01') for b in (books[0],books[-1])]
        groups[mode]=separate(*books,*late)
        log('MATCH',mode=mode,**groups[mode])
    log('PASS',scenarios=len(groups),books=len(KEYS)*len(groups))


if __name__=='__main__':
    target, = sys.argv[1:]
    require(re.fullmatch(r'holding332_[0-9]{2}\.jsonl',target),'output')
    with (HERE/target).open('x') as out:
        def emit(event,**fields):
            item=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(item,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',question='332 contribution of each reservation and exit decision',code={
            p:sha256((HERE/p).read_bytes()).hexdigest() for p in
            ('audit_holding332.py','audit_waiting298.py','audit_exits200.py','audit_marks179.py','audit_reversal.py')})
        try:
            audit(emit)
        except BaseException as e:
            emit('ERROR',error=str(e)[:200])
            raise
