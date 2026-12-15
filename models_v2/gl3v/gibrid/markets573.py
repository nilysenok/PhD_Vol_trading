"""S16. Technical inventory only. All timestamps use the archive's naive Moscow clock."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
ROOT = REPO/'docs/plany/gibrid'
OUT = ROOT/'g006/sources/s16'
XG = REPO.parent/'PhD_Vol_trading_gl3v_xgb'
BARS = XG/'moex_discovery/data/dataset_final/02_external/candles_10m'
START = '2014-01-01'
ENDS = ('2016-12-31','2018-12-31','2019-12-31','2025-12-31','2026-02-03')
PRIOR = dict(zip(ENDS[2:],('T2019','full','extended')))
NAMES = ('CNYRUB_TOM','RGBI','IMOEX')
FIELDS = ['begin','end','close']
STEP = pd.Timedelta(minutes=10)


def read(name,end):
    if name not in NAMES or end not in ENDS:
        raise ValueError('scope')
    path = BARS/(name+'.parquet')
    if not path.resolve().is_relative_to(XG.resolve()):
        raise ValueError('archive')
    limit = (pd.Timestamp(end)+pd.Timedelta(days=1)).date().isoformat()
    where = [(col,op,value) for col in FIELDS[:2]
             for op,value in [('>=',START),('<',limit)]]
    return pq.read_table(path,columns=FIELDS,filters=where).to_pandas()


def raw_sha(frame):
    return sha256(pd.util.hash_pandas_object(frame[FIELDS],index=False).to_numpy().tobytes()).hexdigest()


def panel(frame,end):
    if end not in ENDS:
        raise ValueError('scope')
    begin,stop = [pd.to_datetime(frame[col]) for col in FIELDS[:2]]
    for x in (begin,stop):
        if (x.dt.tz is not None or x.isna().any() or x.lt(START).any()
                or x.ge(pd.Timestamp(end)+pd.Timedelta(days=1)).any()):
            raise ValueError('calendar')
    day = begin.dt.normalize()
    if begin.duplicated().any() or stop.lt(begin).any() or not day.equals(stop.dt.normalize()):
        raise ValueError('timestamps')
    close = frame.close.to_numpy(float)
    if not np.isfinite(close).all() or (close<=0).any():
        raise ValueError('close')
    offset = begin-day-pd.Timedelta(hours=10)
    ok = (offset.ge(pd.Timedelta(0)) & offset.le(STEP*50)
          & (offset%STEP).eq(pd.Timedelta(0)) & stop.lt(begin+STEP))
    dates = pd.DatetimeIndex(day[ok].unique()).sort_values()
    out = np.full((len(dates),51),np.nan)
    out[dates.get_indexer(day[ok]),(offset[ok]//STEP).to_numpy(int)] = close[ok.to_numpy()]
    return pd.DataFrame(out,index=dates)


def digest(g):
    h = sha256()
    for stamp,values in zip(g.index,g.to_numpy()):
        date = stamp.date().isoformat()
        for i in np.flatnonzero(np.isfinite(values)):
            h.update(f'{date}|{i}|{float(values[i]).hex()}\n'.encode('utf-8'))
    return h.hexdigest()


def describe(days,mask):
    full = days[mask.all(axis=1)]
    return dict(days=len(days),full_days=len(full),
                first_full=full[0].date().isoformat() if len(full) else '',
                last_full=full[-1].date().isoformat() if len(full) else '')


def adjacent(mask):
    return mask[:,:-1]&mask[:,1:]


def record(name,end,raw,g):
    v = g.to_numpy()
    mask = np.isfinite(v)
    links = adjacent(mask)
    return dict(end=end,instrument=name,raw_rows=len(raw),sha256_normalized=raw_sha(raw),
                slots=int(mask.sum()),**describe(g.index,mask),adjacent=int(links.sum()),
                equal=int((links&(v[:,1:]==v[:,:-1])).sum()),grid_sha256=digest(g))


def common(end,grids):
    days = pd.DatetimeIndex([])
    for g in grids.values():
        days = days.union(g.index)
    mask = np.logical_and.reduce([g.reindex(days).notna().to_numpy() for g in grids.values()])
    freq = np.bincount(adjacent(mask).sum(axis=1),minlength=51)
    return dict(end=end,**describe(days,mask)),[
        dict(end=end,intervals=i,days=int(v)) for i,v in enumerate(freq)]


def nested(old,previous,raw,g):
    a,b = previous
    cutoff = pd.Timestamp(old)+pd.Timedelta(days=1)
    keep = pd.to_datetime(raw.begin).lt(cutoff)&pd.to_datetime(raw.end).lt(cutoff)
    pd.testing.assert_frame_equal(a.reset_index(drop=True),raw.loc[keep].reset_index(drop=True),check_exact=True)
    pd.testing.assert_frame_equal(b,g.loc[g.index<cutoff],check_exact=True)


def inspect(end,previous=None):
    if end not in ENDS:
        raise ValueError('scope')
    raw = {}
    grids = {}
    records = []
    for name in NAMES:
        r = raw[name] = read(name,end)
        g = grids[name] = panel(r,end)
        records.append(record(name,end,r,g))
        if previous is not None:
            e,rr,gg = previous
            nested(e,(rr[name],gg[name]),r,g)
    count,freq = common(end,grids)
    return (end,raw,grids),dict(sources=records,common=[count],frequency=freq)


def compare(records):
    for key,rows in records.items():
        data = pd.read_csv(OUT/(key+'.csv'),keep_default_na=False)
        got = data.loc[data.end.isin({r['end'] for r in rows})].reset_index(drop=True)
        pd.testing.assert_frame_equal(pd.DataFrame(rows),got,check_exact=True)


def grid(end):
    """Only registered, verified prefixes. Do not retain state between calls."""
    state,records = inspect(end)
    compare(records)
    return state[2]


def audit(check):
    prior = pd.read_csv(ROOT/'proverka/FACTORS441_INPUT_AUDIT.csv').set_index(
        ['period','kind'],verify_integrity=True)
    previous = None
    all_rows = dict(sources=[],common=[],frequency=[])
    for end in ENDS:
        previous,records = inspect(end,previous)
        if end in PRIOR:
            for row in records['sources']:
                old = prior.loc[(PRIOR[end],row['instrument'])]
                if (old.raw_rows!=row['raw_rows'] or old.sha256_normalized!=row['sha256_normalized']):
                    raise ValueError(('441 mismatch',end,row['instrument']))
        for key,rows in records.items():
            all_rows[key].extend(rows)
        print(end,records['common'][0],flush=True)
    if check:
        compare(all_rows)
    else:
        for key,rows in all_rows.items():
            pd.DataFrame(rows).to_csv(OUT/(key+'.csv'),index=False,mode='x')
    print('PASS inventory; common full date at first boundary:',all_rows['common'][0]['full_days']>0)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    audit(parser.parse_args().check)
