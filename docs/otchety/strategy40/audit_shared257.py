"""Identify the same exits and separate delayed entry, size and omitted positions."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from audit_repeated220 import fills
from audit_wait185 import CASES, shared_effect
from audit_marks179 import reconstruct
from audit_reversal import HERE, require, signed

PIN = '3f975f351c30d6db5847df9b0489601a914460d6853209c1d5149c5239652146'


def audit(log):
    from audit_reversal import DATA
    events=list(map(json.loads,signed(HERE/'overlap257_01.jsonl',PIN).splitlines()))
    require(events[0]['event']=='START' and events[-1]['event']=='PASS','prior status')
    books={}
    dates=None
    for row in events:
        if row['event']!='SOURCE' or row['n'] not in (220,257):
            continue
        n=row['n']
        require(row['id']==f'r{n}a' and row['arm']==('A' if n==257 else 'B'),'round')
        def raw(name):
            return BytesIO(signed(DATA/row['id']/name,row['pins'][name]))
        with np.load(raw('signals.npz'),allow_pickle=False) as data:
            days=data['days'].astype('datetime64[D]')
        require(len(days)==1709 and (dates is None or np.array_equal(days,dates)),'calendar')
        dates=days
        for mode,bp in CASES.items():
            with np.load(raw(mode+'.npz'),allow_pickle=False) as data:
                book=data[row['arm']]
            cash,active,_=reconstruct(book,bp,dates)
            books[n,mode]=(fills(book),cash,active)
    for mode,bp in CASES.items():
        prev,earlier,left=books[220,mode]
        morning,later,right=books[257,mode]
        prior,=[r for r in events if r['event']=='OVERLAP' and r['mode']==mode]
        require(len(prev)==401 and len(morning)==111 and not np.any(right&~left),'containment')
        common={(d+1,j):r for (d,j),r in prev.items() if (d+1,j) in morning}
        require(common.keys()==morning.keys(),'preceding session')
        wait=resize=same=0
        parts=[0,0]
        for (d,j),b in morning.items():
            a=common[d,j]
            require(a['sell']//54==5 and b['sell']//54==4 and a['lot']==b['lot'] and
                    np.array_equal(a['marks'][1:5],b['marks'][:4]),'shared marks')
            require(a['buy']==46+int(mode in ('late','joint')) and
                    b['buy']==2+int(mode in ('late','joint')),'entry time')
            delta=shared_effect(a,b,bp)
            wait+=delta
            parts[int(dates[d]>=np.datetime64('2019-01-01'))]+=delta
            resize+=int(b['net'])-int(a['net'])-delta
            same+=int(a['q']==b['q'])
        old=sum(int(r['net']) for r in common.values())
        lost=int(earlier.sum())-old
        require(old==prior['left']['shared_cents'] and lost==prior['left']['other_cents']
                and int(later.sum())==prior['right']['shared_cents'] and
                wait+resize-lost==int(later.sum()-earlier.sum()),'attribution')
        log('MATCH',mode=mode,matched=len(common),same_size=same,entry=wait,
            entry_by_purchase=parts,size=resize,omitted=lost,delta=int(later.sum()-earlier.sum()))


if __name__=='__main__':
    target,=sys.argv[1:]
    require(re.fullmatch('shared257_[0-9]{2}[.]jsonl',target),'target')
    with (HERE/target).open('x') as out:
        def emit(event,**fields):
            stamp=datetime.now(timezone.utc).isoformat()
            print(json.dumps(dict(event=event,calls=0,utc=stamp,**fields),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',prior=PIN,cases=CASES,code={p:sha256((HERE/p).read_bytes()).hexdigest()
             for p in (Path(__file__).name,'audit_repeated220.py','audit_wait185.py',
                       'audit_marks179.py','audit_reversal.py')})
        try:
            audit(emit)
            emit('PASS')
        except BaseException as e:
            emit('ERROR',description=str(e)[:200])
            raise
