"""Intraday RVI availability only, K RVI_470."""
import argparse
import hashlib
from functools import lru_cache
import numpy as np
import pandas as pd
from .sector_inventory import LIMITS,XG,BARS,ROOT,save


@lru_cache(None)
def read(end):
    if end not in LIMITS or not BARS.resolve().is_relative_to(XG.resolve()):
        raise ValueError(end)
    d = pd.read_parquet(BARS,columns=['begin','end','close'],
        filters=[('begin','>=','2014-01-01'),('begin','<=',end+' 23:59:59')])
    t = pd.to_datetime(d.begin)
    s = pd.to_datetime(d.end)
    day = t.dt.normalize()
    if (t.duplicated().any() or day.gt(pd.Timestamp(end)).any()
        or not s.dt.normalize().eq(day).all() or not s.ge(t).all()
        or not (np.isfinite(d.close)&d.close.gt(0)).all()):
        raise ValueError('Нарушена шкала')
    minute = (t-day).dt.total_seconds()/60
    grid = minute.isin(range(600,1101,10))
    allowed = grid & s.lt(t+pd.Timedelta(minutes=10))
    x = d.assign(date=day,minute=minute).loc[allowed].pivot(
        index='date',columns='minute',values='close').reindex(columns=range(600,1101,10)).dropna()
    rows = ''.join(str(i.date())+'|'+'|'.join(float(v).hex() for v in row)+'\n'
                   for i,row in zip(x.index,x.to_numpy()))
    info = dict(end=end,raw=len(d),grid=grid.sum(),usable=allowed.sum(),full=len(x),
                first=x.index.min(),last=x.index.max(),same=(np.diff(x,axis=1)==0).sum(),
                pairs=len(x)*50,sha256=hashlib.sha256(rows.encode()).hexdigest())
    return x,info


def verify(check=True):
    out = ROOT/'rvi470'
    out.mkdir(exist_ok=True)
    table = pd.DataFrame([read(end)[1] for end in LIMITS])
    save(out/'INVENTORY.csv',table.to_csv(index=False),check)


if __name__=='__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--check',action='store_true')
    verify(args.parse_args().check)
