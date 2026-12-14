"""Раздельная проверка каналов передачи скачков."""
import sys

import numpy as np
import pandas as pd

from .krug318_320 import links,estimate,source,warmup,run,K,target
from .g005_outputs import ROOT,DATA
from .round_report import save


def classify(p,e,n):
    a = (e>0).astype(int)+(e>=.5).astype(int)
    return p.assign(E=e,gC=0,gP=(p.state&1)+2*a*(n==322),gS=(p.state&2)+4*a*(n==323))


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    e = np.zeros(len(p))
    if n!=321:
        m = links(period,319)
        idx = m.index.searchsorted(p.date,side='left')
        col = m.columns.get_indexer(p.ticker)
        if (col<0).any():
            raise ValueError('Бумага')
        e = np.vstack([np.zeros(len(m.columns)),m.to_numpy()])[idx,col]
    return estimate(classify(p,e,n),target(p),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'контроль передачи скачков, после full и 2019')


def contrast():
    def column(n):
        d = pd.read_csv(ROOT/f'krug_{n}/REZ.csv',float_precision='round_trip')
        d = d[d.period.isin(['full','T2019'])].copy()
        d['k'] = d.pravilo.str.split('_P').str[-1].astype(int)
        return d.set_index(['period','h','k']).m17
    both,own,prob,size = map(column,[319,321,322,323])
    table = pd.DataFrame(dict(freq=prob-own,size=size-own,interaction=both-prob-size+own))
    if len(table)!=18 or table.isna().any(axis=None):
        raise ValueError('Срез')
    np.testing.assert_allclose(table.sum(axis=1),both-own,atol=1.e-14)
    return table.sort_index().reset_index()


def parts(p):
    dp = p.prob-p.prob0
    ds = p.sizeJ-p.sizeJ0
    a = pd.DataFrame(dict(freq=dp*p.sizeJ0,size=ds*p.prob0,interaction=dp*ds))
    np.testing.assert_array_equal(p.normal,p.normal0)
    np.testing.assert_allclose(a.sum(axis=1),p.prob*p.sizeJ-p.prob0*p.sizeJ0,atol=1.e-13)
    return a.abs().mean().rename_axis('channel').reset_index(name='mean_abs')


if __name__=='__main__':
    n = int(sys.argv[1])
    out = ROOT/f'deep_{n}'
    for k in K:
        q = pd.read_parquet(DATA/f'krug_{n}/H{n}_P{k}_T2019_h22.parquet')
        name = 'CHANNELS.csv' if k==22 else f'CHANNELS_P{k}.csv'
        save(out/name,parts(q).to_csv(index=False),'--check' in sys.argv)
    if n==323:
        save(out/'CONTRAST.csv',contrast().to_csv(index=False),'--check' in sys.argv)
