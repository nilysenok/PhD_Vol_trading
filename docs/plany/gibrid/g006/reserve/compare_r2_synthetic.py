"""Common synthetic contract check, without historical files."""
from pathlib import Path
import numpy as np
import pandas as pd
from switch_r2 import forecast


def read(key):
    path = Path(__file__).resolve().parents[1]/'checks/r2'/f'SYNTHETIC_{key}.csv'
    return pd.read_csv(path,parse_dates=['date','tp'],float_precision='round_trip')


def check():
    history,query,expected = map(read,('HISTORY','QUERY','EXPECTED'))
    keys = ['ticker','date']
    rows = []
    for q in (2,3,4):
        t = pd.Timestamp(2018,3*q-2,1)
        p = query[query.date.dt.quarter.eq(q)]
        rows.append(forecast(history,p,t))
    actual = pd.concat(rows,ignore_index=True).set_index(keys).sort_index()
    ref = expected.set_index(keys).sort_index()
    pd.testing.assert_index_equal(actual.index,ref.index)
    cols = ['prob','za','zb','da','db','dc','ua','ub','uc','wa','wb','wc']
    delta = (actual[cols]-ref[cols]).abs().max()
    print(len(actual),delta)
    for k in cols:
        np.testing.assert_allclose(actual[k],ref[k],atol=0. if k.startswith('u') else 1e-10,rtol=0.)


if __name__=='__main__':
    check()
