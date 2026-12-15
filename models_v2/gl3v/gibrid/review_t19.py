"""Декомпозиция уже открытого теста на границе десятка."""
import argparse

import numpy as np
import pandas as pd

from .g005_outputs import ROOT,DATA,write_csv


def loss(z):
    return z-1-np.log(z)


def summarize(p,name):
    if p.ticker.nunique()!=17 or not p.date.dt.year.eq(2019).all() or p.duplicated(['tp','ticker']).any():
        raise ValueError('Нарушена панель')
    w = 1/(17*p.groupby('ticker').ticker.transform('size'))
    z = p.rv/p[name]
    if not (z.gt(0)&np.isfinite(z)).all():
        raise ValueError(name)
    total = w*loss(z)
    avg = (z*w).sum()
    out = dict(qlike=total.sum(),level=loss(avg))
    for group in ('tp','ticker'):
        key = p[group]
        a = (w*z).groupby(key).transform('sum')/w.groupby(key).transform('sum')
        between = (w*loss(a/avg)).sum()
        within = (w*loss(z/a)).sum()
        np.testing.assert_allclose(out['level']+between+within,out['qlike'],atol=1.e-12,rtol=0.)
        out['between_'+group] = between
        out['within_'+group] = within
    big = z.ge(4)
    cnt = big.groupby(p.tp).transform('sum')
    groups = dict(single=big&cnt.eq(1),few=big&cnt.between(2,5),many=big&cnt.ge(6),rest=~big)
    pieces = pd.DataFrame({'ticker':p.ticker})
    for key,mask in groups.items():
        pieces[key] = total.where(mask,0.)
        out[key] = pieces[key].sum()
        out[key+'_n'] = int(mask.sum())
    if 'D' in p:
        out['div_share'] = total[p.D.gt(0)].sum()/out['qlike']
    papers = pieces.groupby('ticker').sum()
    np.testing.assert_allclose(papers.to_numpy().sum(),out['qlike'],rtol=0.,atol=1e-12)
    return out,papers.reset_index()


def review(n,check):
    if n<140 or n%10:
        raise ValueError(n)
    i = n
    while True:
        rows = pd.read_csv(ROOT/f'krug_{i}/REZ.csv')
        if 'diagnostic_only' not in rows:
            break
        i -= 1
    dest = ROOT/f'review_{n}'
    dest.mkdir(exist_ok=True)
    stats,parts = [],[]
    for row in rows.loc[rows.period=='T2019'].itertuples():
        path = DATA/f'krug_{i}/{row.pravilo}_T2019_h{row.h}.parquet'
        if i>=588:
            from .compact588 import read_registered
            p = read_registered(path)
        else:
            p = pd.read_parquet(path)
        v,t = summarize(p,row.pravilo)
        np.testing.assert_allclose(v['qlike'],row.m17,atol=1e-12,rtol=0)
        stats.append(dict(round=n,source=i,rule=row.pravilo,h=row.h,**v))
        parts.append(t.assign(rule=row.pravilo,h=row.h))
    write_csv(dest/'SUMMARY.csv',pd.DataFrame(stats),check)
    write_csv(dest/'PAPERS.csv',pd.concat(parts,ignore_index=True),check)
    write_csv(dest/'REGISTER.csv',pd.DataFrame([dict(round=n,source=i,period='T2019',
              decompositions=len(stats),paper_rows=sum(map(len,parts)),new_forecasts=0)]),check)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    review(args.n,args.check)
