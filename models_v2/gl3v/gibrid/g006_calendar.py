"""T0. Изолированная проверка дат, фактов и опор. В моделях не импортировать."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .krug159_161 import source
from .state66 import source as history
from .krug36_38_extended import source as extended
from .krug37 import inputs
from .g005_outputs import ROOT
from .round_report import save

DOC = ROOT/'g006/calendar'
END = pd.Timestamp('2026-02-03')


def axis(raw,h):
    if raw.duplicated(['ticker','date']).any() or raw.date.max()>END:
        raise ValueError('Календарь')
    days = pd.DatetimeIndex(raw.date.unique()).sort_values()
    a = raw[['ticker','date','rv']].sort_values(['ticker','date']).reset_index(drop=True)
    by = a.groupby('ticker')
    a['personal'] = by.date.shift(-h)
    a['market'] = a.date.map(pd.Series(days,index=days).shift(-h))
    a['actual'] = by.rv.shift(-h)
    # Прямые суммы для сравнения с альтернативными целями.
    z = pd.concat([by.rv.shift(-j) for j in range(1,h+1)],axis=1)
    a['total'] = z.sum(axis=1,min_count=h)
    a['average'] = a.total/h
    return a


def matched(p,ref,a):
    key = ['ticker','date']
    if p.duplicated(key).any() or ref.duplicated(key).any():
        raise ValueError('Ключ')
    if p[['date','tp']].max().max()>END or ref[['date','tp']].max().max()>END:
        raise ValueError('Граница')
    names = dict(tp='frozen_tp',rv='frozen_y',B='frozen_l',f_harj='frozen_k')
    q = p.merge(ref[key+list(names)].rename(columns=names),on=key,how='outer',validate='1:1',indicator=True)
    if not q._merge.eq('both').all():
        raise ValueError('Неполное пересечение')
    q = q.merge(a.drop(columns='rv'),on=key,how='left',validate='1:1')
    f = q.C*(q.M*(q.w*q.f_harj+(1-q.w)*q.L)+q.D)
    q['formula'] = (q.H152_P22/f-1).abs()
    return q


def inspect(q):
    delay = (q.tp-q.date).dt.days
    out = dict(n=len(q),weekend=q.tp.dt.weekday.ge(5).sum(),
               year_change=q.date.dt.year.ne(q.tp.dt.year).sum(),
               shortest=delay.min(),longest=delay.max(),last=q.date.max(),last_tp=q.tp.max(),
               formula_max=q.formula.max(),formula_bad=(~q.formula.le(1e-12)).sum(),
               personal_bad=q.tp.ne(q.personal).sum(),market_bad=q.tp.ne(q.market).sum(),
               frozen_bad=q.tp.ne(q.frozen_tp).sum())
    for name,col in [('actual','rv'),('frozen_y','rv'),('frozen_k','f_harj'),('frozen_l','L')]:
        out[name+'_bad'] = q[name].ne(q[col]).sum()
        out[name+'_max'] = (q[name]-q[col]).abs().max()
    for c in ('total','average'):
        out[c+'_same'] = q[c].eq(q.rv).sum()
    return out


def evaluate(check):
    data = history(str(END.date()))
    rows,blocks = [],[]
    for h in [1,5,22]:
        a = axis(data,h)
        for start,end in [(2014,2015),(2016,2016),(2014,2017),(2018,2018)]:
            for name,b in a.groupby('ticker'):
                d = b[b.date.dt.year.between(start,end)]
                ok = d.personal.dt.year.between(start,end)
                blocks.append(dict(h=h,start=start,end=end,ticker=name,n=len(d),cross=(~ok).sum(),
                     eligible=(ok&d.actual.gt(0)).sum(),zero=(ok&d.actual.eq(0)).sum()))
        for period in ['full','T2019','extended']:
            ref = extended(37,h) if period=='extended' else inputs(period,h)
            q = matched(source(period,h),ref,a)
            if q.ticker.nunique()!=17:
                raise ValueError('Состав')
            for name,d in q.groupby('ticker'):
                rows.append(dict(period=period,h=h,ticker=name,**inspect(d)))
    for f,items in [('axes',rows),('history',blocks)]:
        save(DOC/(f+'.csv'),pd.DataFrame(items).to_csv(index=False),check)
    r = pd.DataFrame(rows)
    print(r.filter(regex='(_bad$|^n$|_same$)').sum())
    if r.filter(regex='_bad$').drop(columns='market_bad').to_numpy().any():
        raise ValueError('Аудит требует разбора')


if __name__=='__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--check',action='store_true')
    evaluate(args.parse_args().check)
