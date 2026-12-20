"""Split the realised A ledger at the prices of U executions, without trading at the marks."""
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


def interval(r):
    d = 54*int(r['day'])
    start, stop = d+int(r['buy']), d+int(r['sell'])
    require(0 <= start < stop, 'ownership')
    return start, stop


def split_order(a, others, bp):
    """The U quotes are marks. Debit entry costs once, credit net proceeds once."""
    start, stop = interval(a)
    overlaps = []
    for u in others:
        if u['j'] != a['j']:
            continue
        begin, end = interval(u)
        if max(start,begin) < min(stop,end):
            overlaps.append((begin,end,u))
    if not overlaps:
        return 'alone', (int(a['net']),0,0)
    require(len(overlaps)==1, 'multiple evening orders')
    begin,end,u = overlaps[0]
    require(start < begin < stop, 'earlier evening order')
    lag = (begin//54)-(start//54)
    require(lag in range(4), 'evening date')
    units = int(a['q'])
    buy,cost = payment(a['o'],units,bp)
    sale,fee = payment(a['x'],units,-bp)
    mark = payment(u['o'],units,0)[0]
    before = mark-(buy+cost)
    if stop == end:
        require(a['x']==u['x'], 'inconsistent common exit price')
    if end < stop:
        cut = payment(u['x'],units,0)[0]
        shared, after = cut-mark, sale-fee-cut
    else:
        shared, after = sale-fee-mark, 0
    require(before+shared+after==a['net'], 'cash identity')
    return str(lag), (before,shared,after)


def compare(a,u,days,bp,stats):
    blocks = {k:np.zeros((2,4),dtype=np.int64) for k in ('alone','0','1','2','3')}
    held = {}
    for r in u[u['q']>0]:
        held.setdefault(int(r['j']),[]).append(r)
    for r in a[a['q']>0]:
        half = int(days[r['day']]>=np.datetime64('2019-01-01'))
        key, values = split_order(r,held.get(int(r['j']),[]),bp)
        blocks[key][half] += (1,*values)
    separate = blocks['alone']
    require(separate[:,0].tolist()==list(stats['apart']) and
            separate[:,1].tolist()==[round(v*100) for v in stats['outside']], 'separate legs')
    joint = sum(blocks[str(k)] for k in range(4))
    total = separate+joint
    require(total[:,0].sum()==(a['q']>0).sum() and total[:,1:].sum()==a['net'].sum(), 'portfolio')
    return dict(by_lag={k:v.tolist() for k,v in blocks.items()},joint=joint.tolist(),
                count=int(total[:,0].sum()),cents=int(total[:,1:].sum()))


def audit(log):
    [(n,row,journal,folder)] = [r for r in registry(293) if r[0]==293]
    root,pins = trace(row,journal,folder)
    log('SOURCE',run=root.name,pins=pins,report=row['report_sha256'])
    with np.load(BytesIO(signed(root/'signals.npz',pins['signals.npz'])),allow_pickle=False) as signals:
        days = signals['days'].astype('datetime64[D]')
    require(len(days)==1709 and np.all(days[1:]>days[:-1]) and
            str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30','calendar')
    report = json.loads(signed(root/'summary.json',pins['summary.json']))['scenarios']
    require(set(report)==set(SCENARIOS),'scenario coverage')
    for mode in SCENARIOS:
        bp = 12 if mode=='b12' else 7 if mode in ('b7','joint') else 2
        delay = int(mode in ('late','joint'))
        name = mode+'.npz'
        with np.load(BytesIO(signed(root/name,pins[name])),allow_pickle=False) as raw:
            a,u = raw['A'],raw['U']
        for k,b in [('A',a),('U',u)]:
            cash,_,_ = reconstruct(b,bp,days)
            require(int(cash.sum())==round(report[mode]['arms'][k]['net']*100),'portfolio settlement')
        require(np.isin(a['buy']-delay,range(10,44,3)).all() and (u['buy']==46+delay).all(),
                'entry times')
        detail = compare(a,u,days,bp,report[mode]['extra']['A'])
        log('MATCH',mode=mode,**detail)
    log('PASS',scenarios=len(SCENARIOS),books=2*len(SCENARIOS))


if __name__=='__main__':
    target, = sys.argv[1:]
    require(re.fullmatch(r'timing293_[0-9]{2}\.jsonl',target),'output')
    with (HERE/target).open('x') as out:
        def emit(event,**fields):
            item=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(item,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',question='293A before, during and after 293U',code={
            p:sha256((HERE/p).read_bytes()).hexdigest() for p in
            ('audit_timing293.py','audit_exits200.py','audit_marks179.py','audit_reversal.py')})
        try:
            audit(emit)
        except BaseException as e:
            emit('ERROR',error=str(e)[:200])
            raise
