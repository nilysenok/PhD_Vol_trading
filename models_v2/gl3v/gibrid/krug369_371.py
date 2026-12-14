"""Вероятность первого обновления действующей версии плана."""
from functools import lru_cache
import subprocess
import sys

import numpy as np
import pandas as pd

from .krug273_275 import source, projected, plans, regress, K, run, warmup
from .meetings_daily import checked, YEARS


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_updates369.py'],check=True)


def history(events,n):
    # Каждая строка риска появляется только в день наблюдения.
    key = ['isin','ref']
    a = events[events.status.isin(['plan','cancel','fact','unknown'])].copy()
    a['known'] = pd.to_datetime(a.known)
    a['plan'] = pd.to_datetime(a.plan)
    a = a.sort_values(['time','id']).drop_duplicates(key+['known'],keep='last')
    a['stage'] = 370+a.duplicated(key).astype(int)
    ids = set()
    log = []
    for _,g in a.groupby(key):
        prev = None
        for row in g.itertuples():
            if prev is not None:
                # Только последняя строка интервала может нести метку.
                add(log,prev,row)
            prev = None
            if row.status=='plan' and row.plan>=row.known and n in (369,row.stage):
                prev = row
                ids.add(str(row.id))
        if prev is not None:
            add(log,prev,None)
    df = pd.DataFrame(log,columns=['age','seen','kind'])
    return ids,{d:[np.sort(g.seen[g.kind==j].to_numpy(dtype='datetime64[D]'))
                   for j in range(4)] for d,g in df.groupby('age')}


def add(log,prev,row):
    stop = min(prev.plan,row.known) if row else prev.plan
    for d in range(1,(stop-prev.known).days+1):
        day = prev.known+pd.Timedelta(days=d)
        kind = 0
        if row and row.known==day:
            kind = (1 if row.plan==prev.plan else 2) if row.status=='plan' else 3
        log.append((d,day,kind))


@lru_cache(None)
def archive(n):
    return history(pd.concat([checked(y) for y in YEARS]),n)


def signals(p,active,hist):
    ids,log = hist
    a = active[active.id.astype(str).isin(ids)]
    q = p[['date','ticker','PF']].assign(idx=np.arange(len(p))).merge(a,on=['date','ticker'])
    q['due'] = q.PF+pd.Timedelta(days=1)
    q = q[q.due.gt(q.date)&q.due.le(q.plan)]
    t = q.date.to_numpy(dtype='datetime64[D]')
    lo = (q.date-q.known).dt.days.to_numpy()
    hi = (q.due-q.known).dt.days.to_numpy()
    survive = np.ones(len(q))
    out = np.zeros((len(p),3))
    for d in sorted(log):
        i = np.flatnonzero((lo<d)&(d<=hi))
        if not len(i):
            continue
        counts = np.column_stack([np.searchsorted(v,t[i],side='right') for v in log[d]])
        total = counts.sum(axis=1)
        prob = counts/np.maximum(total[:,None],1)
        end = hi[i]==d
        np.add.at(out,q.idx.to_numpy()[i[end]],survive[i[end],None]*prob[end,1:])
        survive[i] *= np.where(total>0,prob[:,0],1.)
    return out


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return regress(p,signals(projected(period,h),plans(),archive(n)),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'риск обновления плана после full и 2019')
