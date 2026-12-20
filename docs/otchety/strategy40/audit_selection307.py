"""Identify the contribution of the orders missing from the ten-way S2 comparison."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
import re
import sys

import numpy as np

from audit_night307 import ROUTE, WINDOW, ordered, same_reservations
from audit_reversal import HERE, registry, require, signed, trace
from audit_waiting298 import halves, quote

RECEIPT = '99ffdc7b227c395c151562e117cf42535283bea17025598debfe353a45e26fab'


def decompose(own,other,late):
    for x in (own,other):
        for k in ROUTE:
            same_reservations(own['T'],x[k])
    q,z = [np.minimum.reduce([x[k]['q'] for k in ROUTE]) for x in (own,other)]
    common = np.minimum(q,z)
    paired = common>0
    excluded = (q>0)&~paired
    def cost(size):
        return quote(own['T'],size,2)-quote(own['C'],size,2)
    raw = cost(q)
    matched = cost(common)
    size = np.where(paired,matched-raw,0)
    missing = np.where(excluded,raw,0)
    require(np.array_equal(raw-missing+size,matched),'composition')
    groups = {}
    for i in np.flatnonzero(excluded):
        key = ' '.join(k+'.'+str(other[k]['status'][i]) for k in ROUTE if other[k]['q'][i]==0)
        require(key,'reason')
        groups.setdefault(key,np.zeros(len(q),bool))[i] = True
    require(np.array_equal(sum(groups.values(),np.zeros(len(q),int)),excluded),'partition')
    def item(mask):
        return dict(count=halves(mask,late),cents=halves(np.where(mask,raw,0),late))
    return dict(raw=item(q>0),lost=item(excluded),retained=item(paired),
                lowered=halves(paired&(common<q),late),size=halves(size,late),
                matched=halves(matched,late),reasons={k:item(v) for k,v in sorted(groups.items())})


def audit(log):
    steps = list(map(json.loads,signed(HERE/'night307_01.jsonl',RECEIPT).splitlines()))
    require(steps[-1]['event']=='PASS' and steps[-2]['event']=='LAG','previous')
    for name,pin in steps[0]['code'].items():
        signed(HERE/name,pin)
    [(num,row,journal,folder)] = [r for r in registry(307) if r[0]==307]
    root,pins = trace(row,journal,folder)
    require(root.name==steps[1]['run'] and pins==steps[1]['pins'],'sources')
    def raw(name):
        return BytesIO(signed(root/name,pins[name]))
    log('SOURCE',run=root.name,pins=pins)
    with np.load(raw('signals.npz'),allow_pickle=False) as signals:
        days = signals['days'].astype('datetime64[D]')
    groups = {}
    for m in ['base','late']:
        with np.load(raw(m+'.npz'),allow_pickle=False) as data:
            groups[m] = {k:ordered(data[k]) for k in ROUTE}
    late = days[groups['base']['T']['trigger_day']]>=WINDOW
    for m,n in [('base','late'),('late','base')]:
        result = decompose(groups[m],groups[n],late)
        own, = [v['all'] for v in steps if v.get('mode')==m]
        joint = steps[-2]['all']
        for target,matched,amount in ((own,'raw',result['raw']['cents']),
                                      (joint,'retained',result['matched'])):
            require(target['count']==result[matched]['count']
                    and target['effects'][m]['TC']==amount,'prior reconciliation')
        log('MATCH',mode=m,**result)
    log('PASS')


if __name__=='__main__':
    target, = sys.argv[1:]
    require(re.fullmatch(r'selection307_[0-9]{2}\.jsonl',target),'output')
    with (HERE/target).open('x') as out:
        def emit(event,**fields):
            entry = dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(entry,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',question='307: attrition and size on common T-U-A-B-C executions',prior=RECEIPT,
             code=sha256((HERE/'audit_selection307.py').read_bytes()).hexdigest())
        try:
            audit(emit)
        except BaseException as e:
            emit('ERROR',error=str(e)[:200])
            raise
