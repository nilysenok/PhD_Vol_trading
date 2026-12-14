"""Competing revisions of the current notice, observed in calendar time."""
from collections import defaultdict
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug273_275 import projected,source,regress,run,K,ENDS
from .disclosure_state import audit,source as notices


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_notice429.py'],check=True)


def warmup():
    audit()


def stamp(t):
    return pd.Timestamp(t).toordinal()


def label(old,new):
    if new is None:
        return 0
    if new.cancel=='True':
        return 1
    def fields(r):
        return tuple(None if pd.isna(x) else x for x in (r.amount,r.currency,r.record))
    return 2 if fields(old)!=fields(new) else 3


def timeline(messages,last):
    train = defaultdict(list)
    active = defaultdict(list)
    for _,g in messages[messages.known<=last].groupby(['isin','ref']):
        seq = list(g.sort_values('known').itertuples())
        for row,new in zip(seq,seq[1:]+[None]):
            start = stamp(row.known)
            stop = stamp(new.known) if new else stamp(last)+1
            if stop<=start:
                raise ValueError('Повторная версия в один день')
            if row.cancel=='True':
                continue
            end = stamp(row.record) if pd.notna(row.record) else stamp(last)+100000
            j = int(row.cash>0)
            for d in range(start,min(stop,end+1)):
                age = d-start
                active[d,row.ticker].append((j,age,end))
                if d+1<stamp(last):
                    y = label(row,new) if d+1==stop else 0
                    train[d+1].append((row.ticker,j,age,y))
    return train,active


def rates(counts,stock,j,age,n):
    def group(key):
        return counts.get(key,np.zeros(4))
    a = group((None,None,age))
    f = a[1:]/(1+a.sum())
    if n>=430:
        a = group((None,j,age))
        f = (a[1:]+f)/(1+a.sum())
    if n==431:
        a = group((stock,j,age))
        f = (a[1:]+17*f)/(17+a.sum())
    return f


def signal(keys,events,n):
    x = np.zeros((len(keys),3))
    last = min(keys.date.max(),pd.Timestamp('2025-12-31'))
    train,active = timeline(events,last)
    dates = iter(sorted(train))
    update = next(dates,None)
    counts = defaultdict(lambda:np.zeros(4))
    for row in keys.reset_index(drop=True).sort_values('date').itertuples():
        pos = row.Index
        if row.date>last or row.PF<=row.date:
            continue
        t = stamp(row.date)
        stock = row.ticker
        if (t,stock) not in active:
            continue
        while update is not None and update<t:
            for i,j,age,y in train[update]:
                for group in ((None,None,age),(None,j,age),(i,j,age)):
                    counts[group][y] += 1
            update = next(dates,None)
        due = stamp(row.PF)-1
        for j,age,end in active[t,stock]:
            if due>end:
                continue
            survival = 1.
            for a in range(age,age+due-t+1):
                f = rates(counts,stock,j,a,n)
                if a==age+due-t:
                    x[pos] += survival*f
                survival *= 1-f.sum()
    return x


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    keys = projected(period,h)
    x = signal(keys,notices(ENDS[period]),n)
    return regress(p,x,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'изменение условий DVCA после full и 2019')
