"""Границы группового масштаба. Результат не является прогнозом."""
import argparse

import numpy as np
import pandas as pd

from .g005_outputs import write_csv,register
from .krug66_68 import DATA,ROOT,HS,read_inputs
from .krug87_89 import RULES

SUPPORT = {'POINT':0,'WEEK':7,'MONTH':31}


def inputs(period,h):
    p,_ = read_inputs(period,h)
    parts = []
    event = np.zeros(len(p),bool)
    for i,variants in RULES.items():
        for variant in variants:
            name = f'H{i}_{variant}'
            d = pd.read_parquet(DATA/f'krug_{i}/{name}_{period}_h{h}.parquet')
            pd.testing.assert_frame_equal(p,d[p.columns],check_exact=True)
            parts.append(d[name].to_numpy())
            event |= d.D.to_numpy()>0
    assert len(parts)==9 and p.ticker.nunique()==17
    p['P'] = np.mean(parts,axis=0)
    p['event'] = event
    return p


def distance(p):
    days = p.date.to_numpy(dtype='datetime64[D]').astype(int)
    out = np.full(len(p),np.inf)
    for ix in p.groupby('ticker').indices.values():
        hits = np.sort(days[ix][p.event.to_numpy()[ix]])
        if hits.size:
            k = hits.searchsorted(days[ix])
            out[ix] = np.minimum(abs(days[ix]-hits[np.maximum(0,k-1)]),
                                 abs(days[ix]-hits[np.minimum(len(hits)-1,k)]))
    return out


def evaluate(p,n):
    if p.ticker.nunique()!=17 or p.duplicated(['date','ticker']).any():
        raise ValueError('Нарушена панель')
    w = 1/(17*p.groupby('ticker').date.transform('size'))
    z = p.rv/p.P
    if not (np.isfinite(z)&z.gt(0)).all():
        raise ValueError('Нарушена область логарифма')
    a = p.baseline/p.f_harj
    groups = {'DAY':np.zeros(len(p)), 'HALF':a.gt(1), 'THIRD':a.gt(1.1).astype(int)-a.lt(.9).astype(int)}
    table = pd.DataFrame(dict(date=p.date,w=w,wz=w*z,wl=w*np.log(z)))
    dist = distance(p)
    for key in groups if n==90 else SUPPORT:
        table['label'] = groups[key] if n==90 else 0
        free = np.zeros(len(p),bool) if n==90 else dist<=SUPPORT[key]
        g = table.loc[~free].groupby(['date','label']).sum()
        if n==91:
            bound = (g.wz-g.w-g.wl).sum()
        else:
            bound = (g.w*np.log(g.wz/g.w)-g.wl).sum()
        if not np.isfinite(bound) or bound < -1e-12:
            raise ValueError('Нарушена граница')
        yield dict(pravilo=f'H{n}_{key}',m17=bound,n=len(p),free=int(free.sum()),diagnostic_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=(90,91,92))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    n = args.n
    doc = ROOT/f'krug_{n}'
    doc.mkdir(exist_ok=True)
    records = []
    for period in ('full','T2019','extended'):
        for h in HS:
            base = inputs(period,h)
            for tag in ([period,'full_bez2022'] if period=='full' else [period]):
                p = base if tag==period else base[base.date.dt.year.ne(2022)]
                for row in evaluate(p,n):
                    records.append(dict(h=h,period=tag,**row))
    scores = pd.DataFrame(records)
    tabs = register(n,scores,'диагностическая граница после full и 2019')
    tabs[f'OTKRYTIYA_k{n}']['vid'] = 'диагностика'
    for k,t in dict(REZ=scores,**tabs).items():
        write_csv(doc/f'{k}.csv',t,args.check)
    print(scores.pivot(index=['period','pravilo'],columns='h',values='m17'))


if __name__=='__main__':
    main()
