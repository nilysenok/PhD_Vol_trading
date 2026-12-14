"""Inventory of the seven sector series, without forecasts or target joins."""
import argparse
import hashlib
from functools import lru_cache
import pandas as pd
from .krug108_110 import XG,BARS,daily
from .g005_outputs import ROOT
from .round_report import save

NAMES = 'MOEXCH MOEXCN MOEXEU MOEXFN MOEXMM MOEXOG MOEXTL IMOEX'.split()
LIMITS = ['2016-12-31','2018-12-31','2019-12-31','2025-12-31','2026-02-03']
OUT = ROOT/'sector'


@lru_cache(None)
def panels(end):
    if end not in LIMITS:
        raise ValueError('Граница')
    result = {}
    rows = []
    for name in NAMES:
        path = BARS.with_name(name+'.parquet')
        if not path.resolve().is_relative_to(XG.resolve()):
            raise ValueError('Архив')
        x = pd.read_parquet(path,columns=['begin','end','close'],
            filters=[('begin','>=','2014-01-01'),('begin','<=',end+' 23:59:59')])
        d = daily(x)
        if d.empty or d.index.max()>pd.Timestamp(end):
            raise ValueError(name)
        result[name] = d
        buf = ''.join(f'{i:%Y-%m-%d}|{row.n}|{float(row.r).hex()}|{float(row.e).hex()}\n'
                      for i,row in zip(d.index,d.itertuples()))
        rows.append((end,name,len(x),len(d),d.index.min(),d.index.max(),
                     hashlib.sha256(buf.encode()).hexdigest()))
    idx = pd.concat([d.r for d in result.values()],axis=1).dropna().index
    rows.append((end,'ALL','',len(idx),idx.min(),idx.max(),''))
    return result,rows


def verify(check=True):
    rows = [r for end in LIMITS for r in panels(end)[1]]
    data = pd.DataFrame(rows,columns=['end','name','bars','days','first','last','sha256'])
    OUT.mkdir(exist_ok=True)
    save(OUT/'INVENTORY.csv',data.to_csv(index=False),check)


if __name__=='__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--check',action='store_true')
    verify(args.parse_args().check)
