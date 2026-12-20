"""Re-encode a saved projection with c104_artifacts.save_table's exact stream format."""
from io import BytesIO

import pandas as pd
import numpy as np

from envelope import SYMBOLS, require, sha

EMPTY = {'orders','ledger','events','decisions','crossings'}


def encode(frame, record, name, folder):
    """Only original zero-row trace schemas may differ. Never cast observations."""
    require(isinstance(frame,pd.DataFrame) and frame.columns.is_unique
            and set(record)=={'path','rows','columns','dtypes','sha256'}
            and record['path']==folder+'/primary/'+name+'.parquet','past table location '+name)
    require(list(frame)==record['columns'] and type(record['rows']) is int
            and len(frame)==record['rows'] and frame.index.name is None
            and frame.index.equals(pd.RangeIndex(len(frame))),'past table shape '+name)
    if not len(frame) and name in EMPTY:
        types = {c:'bool' if c=='selected' and name=='decisions' else 'object' for c in frame}
        require(list(types.values())==record['dtypes'],'old empty schema '+name)
        frame = frame.astype(types)
    require(list(map(str,frame.dtypes))==record['dtypes'],'past dtypes '+name)
    with BytesIO() as stream:
        frame.to_parquet(stream,index=False)
        data = stream.getvalue()
    require(sha(data)==record['sha256'],'past Parquet SHA '+name)
    return data


def time_hashes(positions,frames):
    """Include every raw time, even without any decision, execution or open position."""
    require(set(frames)==set(SYMBOLS)==set(positions.ticker),'time coverage')
    for ticker,part in positions.groupby('ticker',sort=False):
        item = frames[ticker]
        ts = pd.DatetimeIndex(part.vremya)
        require(len(ts)==item['rows']>0 and ts.tz is None and not ts.hasnans and ts.is_unique
                and ts.is_monotonic_increasing and np.array_equal(part.bar,np.arange(len(ts)))
                and sha(ts.asi8.astype('<i8').tobytes())==item['time_sha256'],'time inventory '+ticker)
