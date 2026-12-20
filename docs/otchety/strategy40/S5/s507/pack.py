"""Lossless role-local positions, with reconstruction against a pinned reference projection."""
import io
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

from capital05_money import WEIGHT
from r05_adapter import PAPERS, require
from s507.schema import NAMES

BASE = 'REF118'
BOOKS = NAMES[1:]
DAYS = int((np.datetime64('2021-12-31')-np.datetime64('2014-01-01')).astype(int))
D = DAYS*17
W = int(np.busday_count('2014-01-01','2021-12-31'))*17
R = int(np.busday_count('2015-01-01','2021-12-31'))*17
RAW,STD = D*144,W*54


def limit(name,table):
    require(name in NAMES,'book identity')
    count = (1 if name in (BASE,'E_REF') else 2 if name.startswith('E_') else 1)*R
    if table.startswith('c105_rate_'):
        return DAYS
    maxima = dict(positions=RAW,vector=RAW,dni=D,rate=DAYS,trades=count,transitions=2*count,
                  best5_selected=(count+19)//20,best5_ranking=count,best5_reduced_days=D,
                  cash=count,requests=count,opportunity=R,context=R,source_calendar=DAYS,source_common=D,
                  source_native=STD,evening=W,crossings=2*41*W,ledger=2*count,decisions=W,
                  events=W,orders=R,units=17)
    require(table in maxima,'unknown shape '+table)
    return maxima[table]


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def parquet(frame):
    return frame.to_parquet(index=False,engine='pyarrow')


def shape(frame):
    return dict(rows=len(frame),types=list(map(str,frame.dtypes)),columns=list(frame))


def inspect(frame):
    require(frame.columns.is_unique and 0<len(frame)<=RAW and
            frame.index.equals(pd.RangeIndex(len(frame))) and frame.position.dtype==np.dtype(float),
            'position schema')
    require(set(frame.ticker)==set(PAPERS) and not frame.ticker.isna().any(),'universe')
    require(np.array_equal(frame.groupby('ticker',sort=False).cumcount().to_numpy(),
                           frame.bar.to_numpy()),'bar ordering')
    for _,part in frame.groupby('ticker',sort=False):
        require(part.vremya.is_unique and part.vremya.is_monotonic_increasing,'time order')


def shared(ref):
    inspect(ref)
    require(np.isin(ref.position,[0.,1.]).all(),'reference weights')
    return ref.drop(columns='position')


def project(projection,frame,role,name):
    require(role in ('author','independent') and name in BOOKS,'identity')
    inspect(frame)
    common = frame.drop(columns='position')
    pd.testing.assert_frame_equal(common,projection,check_exact=True,check_dtype=True)
    require(np.isin(frame.position,[0.,WEIGHT]).all(),'notional')
    vector = pd.DataFrame(dict(row=np.arange(len(frame),dtype=np.int32),
                               position=frame.position.to_numpy(copy=False)))
    pin = dict(role=role,book=name,shape=shape(frame),static=sha(parquet(projection)),
               source=sha(parquet(frame)),vector=sha(parquet(vector)))
    return vector,pin


def unpack(projection,vector,pin,role,name):
    require(name in BOOKS and pin['book']==name and pin['role']==role and
            role in ('author','independent'),'wrong book')
    require(list(vector)==['row','position'] and vector.position.dtype==np.dtype(float)
            and vector.row.dtype==np.dtype('int32') and len(projection)==len(vector)==pin['shape']['rows']
            and vector.index.equals(pd.RangeIndex(len(vector))) and
            np.array_equal(vector.row,np.arange(len(vector))) and
            np.isin(vector.position,[0.,WEIGHT]).all(),'damaged vector')
    require(sha(parquet(vector))==pin['vector'] and sha(parquet(projection))==pin['static'],
            'changed component')
    original = projection.copy(deep=False)
    original.insert(pin['shape']['columns'].index('position'),'position',vector.position.to_numpy())
    inspect(original)
    require(shape(original)==pin['shape'] and sha(parquet(original))==pin['source'],'wrong reconstruction')
    return original


def check_rebuild(base,frame,role,name):
    projection = shared(base)
    values,pin = project(projection,frame,role,name)
    decoded = pd.read_parquet(io.BytesIO(parquet(values)))
    restored = unpack(projection,decoded,pin,role,name)
    require(parquet(frame)==parquet(restored),'byte mismatch')
    return pin
