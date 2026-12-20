"""Audit S3-180 fees on booked trades in integer sixths of one slot."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from audit_trend import HERE, need, saved, signed


def charges(book,scenario,tag):
    w,f,h,d,c=(book[scenario+'_'+k] for k in ('weight','fills','held','rebalance','C'))
    need(w.shape==f.shape==h.shape==d.shape==(1909*9,17) and c.shape==(1909,17),'shapes')
    units=np.rint(w*6).astype(int)
    need(np.array_equal(units/6,w) and np.isin(units,[0,3 if tag=='A' else 4,6]).all(),'grid')
    before=np.zeros_like(units)
    before[1:]=units[:-1]
    move=units-before
    need(np.array_equal(f,(units>0).astype(int)-(before>0).astype(int)) and
         np.array_equal(h,units>0) and np.max(np.count_nonzero(units,axis=1))<=3,'holding')
    need(np.max(np.abs(d-move/6))<=1e-16 and not units[:144*9].any(),'turnover')
    partial=(f==0)&(move!=0)
    if tag=='E':
        need(not partial.any(),'control')
    else:
        need((move[partial]==(-3 if tag=='A' else 2)).all(),'fractional change')
    # One slot equals one third of the portfolio. C is expressed per asset before dividing by 17.
    gross=np.abs(move).reshape(1909,9,17).sum(1)
    fee=gross*17/36000
    err=float(np.max(np.abs(fee-c)))
    need(np.isfinite(err) and err<1e-15,'commission')
    need(int(move.sum())==int(units[-1].sum()),'open balance')
    return dict(sixths=int(gross.sum()),partial_sixths=int(np.abs(move[partial]).sum()),
                partial=int(partial.sum()),entries=int((f>0).sum()),closed=int((f<0).sum()),
                edge=int(units[-1].sum()),error=err)


def audit(log):
    folder,_,pins,_,panel=saved(180)
    need(panel['last']=='2021-12-30','cutoff')
    for tag in ('A','B','E'):
        log('SOURCE',tag=tag,sha=pins[tag])
        with np.load(BytesIO(signed(folder/(tag+'.npz'),pins[tag])),allow_pickle=False) as b:
            for s in (('main',) if tag=='E' else ('main','entry','exit','both')):
                log('VERIFIED',mode=s,tag=tag,**charges(b,s,tag))


if __name__=='__main__':
    target,=sys.argv[1:]
    need(re.fullmatch('fractions180_[0-9]{2}[.]jsonl',target),'scope')
    with (HERE/target).open('x') as out:
        def emit(event,**fields):
            stamp=datetime.now(timezone.utc).isoformat()
            print(json.dumps(dict(event=event,calls=0,utc=stamp,**fields),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',code={p:sha256((HERE/p).read_bytes()).hexdigest()
                            for p in (Path(__file__).name,'audit_trend.py')})
        try:
            audit(emit)
            emit('PASS')
        except BaseException as e:
            emit('ERROR',description=str(e)[:200])
            raise
