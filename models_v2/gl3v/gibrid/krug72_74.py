"""Специальные сессии по опубликованным версиям расписания."""
import argparse
import hashlib

import numpy as np
import pandas as pd

from .calendar72 import DIR, load_facts, schedule
from .g005_outputs import run, write_csv, ROOT

RULES = {72:('ALL','PUBLIC','KNOWN'),73:('SAT','FIRST','JOINT'),74:('LOG','STOCK','RECENT')}


def history(p, group, logged=False, recent=None):
    """Доступность по дате факта. Считаем уже созревшие группы."""
    sums = np.zeros(len(p))
    counts = np.zeros(len(p))
    r = p.rv/p.baseline
    eligible = group.notna() & r.gt(0) & np.isfinite(r)
    for label in group.dropna().unique():
        mask = group.eq(label)
        subset = eligible & mask
        values = r.loc[subset]
        if logged:
            values = np.log(values)
        stat = values.groupby(p.loc[subset,'tp']).agg(['sum','count']).sort_index()
        pref = np.vstack((np.zeros(2),stat.to_numpy().cumsum(axis=0)))
        right = stat.index.searchsorted(p.loc[mask,'date'],side='left')
        left = np.maximum(0,right-recent) if recent else np.zeros_like(right)
        sums[mask],counts[mask] = (pref[right]-pref[left]).T
    return sums,counts


def multiplier(p,cal,rule):
    active = cal.special
    labels = pd.Series(0,index=p.index)
    if rule=='SAT':
        labels = cal.Q.dt.dayofweek.where(cal.Q.dt.dayofweek.ge(5),-1)
    if rule=='FIRST':
        labels = cal['first'].astype(int)
    if rule=='JOINT':
        labels = p.date.dt.dayofweek.ge(5).astype(int)
    sums,counts = history(p,labels.where(active),logged=rule=='LOG',recent=8 if rule=='RECENT' else None)
    if rule=='LOG':
        return np.exp(sums/(counts+17)),counts
    m = (sums+17)/(counts+17)
    if rule=='STOCK':
        indiv,num = history(p,p.ticker.where(active))
        m = (indiv+17*m)/(num+17)
    return m,counts


def calculate(base,period,h,n):
    facts = load_facts()
    keys = base[['ticker','date']]
    result = {}
    schedules = {}
    for rule in RULES[n]:
        mode = rule if n==72 else 'KNOWN'
        if mode not in schedules:
            schedules[mode] = schedule(keys,h,mode,facts)
        cal = schedules[mode]
        p = base.copy()
        p[['Q','special','first']] = cal
        m,count = multiplier(base,cal,rule)
        p['M'],p['used'] = m,count.astype(int)
        name = f'H{n}_{rule}'
        p[name] = p.baseline_reference + (m-1)*p.baseline
        if not p.loc[~cal.special,name].equals(p.loc[~cal.special,'baseline_reference']):
            raise ValueError('Изменилась обычная сессия')
        if period=='T2019' and cal.special.any():
            raise ValueError('Раннее срабатывание')
        result[rule] = p
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=RULES)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    run(args.n,args.check,RULES[args.n],calculate,
        'расписание до дня прогноза, идея после просмотра full и 2019')
    hashes = [dict(source=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
              for p in sorted(DIR.glob('*.csv'))]
    write_csv(ROOT/f'krug_{args.n}/CALENDAR_MANIFEST.csv',pd.DataFrame(hashes),args.check)


if __name__=='__main__':
    main()
