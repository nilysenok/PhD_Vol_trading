"""Leave two calendar or issuer contributions out of the signed 148C outcome."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from audit_trend import FIRST, HERE, RUN, S3, matrices_for, need, saved, signed


SYMBOLS = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
AUDIT = 'aaf31da1e6d8773320c7edc7739626cd0bb815a3c99e5e7f9285b2ab81fc061a'


def pairs(values):
    total = math.fsum(values.values())
    with_one = {k: total - v for k,v in values.items()}
    records = []
    for i,j in combinations(values, 2):
        x = math.fsum(v for k,v in values.items() if k != i and k != j)
        need(math.isclose(x, total-values[i]-values[j], abs_tol=1e-10), 'pair')
        records.append((x,i,j))
    worst,a,b = min(records)
    return dict(count=len(records),nonpositive=sum(r[0]<=0 for r in records),
                worst=[a,b],remaining=worst,single=min(with_one.values()),total=total)


def inspect(emit):
    rows = [json.loads(v) for v in signed(HERE/'trend149_01.jsonl',AUDIT).splitlines()]
    need(rows[-1]['event']=='PASS','audit incomplete')
    source = json.loads(signed(S3/'INPUT70.json',FIRST))
    need(source['last']=='2021-12-30','boundary')
    panel = signed(RUN/'s3-70/u6.parquet',source['local']['u6'])
    dates = pd.read_parquet(BytesIO(panel),columns=[]).index
    need(len(dates)==1765 and dates.is_unique and dates.is_monotonic_increasing and
         dates[0]==pd.Timestamp('2015-01-05') and dates[-1]==pd.Timestamp(source['last']),'dates')
    folder,records,hashes,_,_ = saved(148)
    emit('PINS',books={k:hashes[k] for k in ('C','K0','K1')},calendar=source['local']['u6'])
    net = {}
    for name in ('C','K0','K1'):
        with np.load(BytesIO(signed(folder/(name+'.npz'),hashes[name])), allow_pickle=False) as data:
            _,g,c=matrices_for(data,'main',len(dates))
            net[name]=g-c
    for control in ('K0','K1'):
        contrast, = [r for r in rows if r.get('key')=='148C' and r.get('control')==control]
        delta = (net['C']-net[control])*100/17
        parts = (('full',np.ones(len(dates),bool)),('h1',dates.year<2019),('h2',dates.year>=2019))
        for label,mask in parts:
            panel = delta[mask]
            months = dates[mask].strftime('%Y-%m')
            years = dates[mask].year
            groups = dict(year={str(y):math.fsum(panel[years==y].flat) for y in sorted(set(years))},
                          month={m:math.fsum(panel[months==m].flat) for m in sorted(set(months))},
                          ticker={s:math.fsum(panel[:,i]) for i,s in enumerate(SYMBOLS)})
            expected = math.fsum(contrast[h]['main'] for h in ('h1','h2') if label in (h,'full'))
            for kind,values in groups.items():
                summary = pairs(values)
                need(abs(summary['total']-expected)<1e-10,'signed comparison')
                emit('RESULT',control=control,part=label,unit=kind,**summary)


def run(filename):
    need(re.fullmatch(r'pairs148_\d\d.jsonl',filename),'new file name')
    with (HERE/filename).open('x') as out:
        def emit(event,**details):
            record=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**details)
            print(json.dumps(record,allow_nan=False,sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',inputs=FIRST,audit=AUDIT,scope='148C main K0 K1 signed outcomes only',
             code={p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),HERE/'audit_trend.py')})
        try:
            inspect(emit)
        except BaseException as exc:
            emit('ERROR',description=str(exc)[:240])
            raise
        emit('PASS')


if __name__=='__main__':
    run(sys.argv[1])
