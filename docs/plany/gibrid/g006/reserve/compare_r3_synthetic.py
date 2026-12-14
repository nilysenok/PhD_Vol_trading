"""Cross-check only on common synthetic R3 fixtures."""
from pathlib import Path
import numpy as np
import pandas as pd
from cross_r3 import KEYS,FORECASTS,NEW,FLAGS,predictions


def read(key,prefix):
    path = Path(__file__).resolve().parents[1]/'checks/r3'/f'{prefix}_{key}.csv'
    p = pd.read_csv(path,float_precision='round_trip')
    for f in ('date','tp'):
        if f in p:
            p[f] = pd.to_datetime(p[f])
    return p


def check(prefix):
    history,query,expected = map(lambda key: read(key,prefix),('HISTORY','QUERY','EXPECTED'))
    query = query[KEYS+FORECASTS]
    rows = []
    for q in (2,3,4):
        t = pd.Timestamp(2018,3*q-2,1)
        p = query[query.date.dt.quarter.eq(q)]
        if len(p):
            rows.append(predictions(history,p,t))
    actual = pd.concat(rows,ignore_index=True).set_index(KEYS).sort_index()
    ref = expected.set_index(KEYS).sort_index()
    pd.testing.assert_index_equal(actual.index,ref.index)
    precise = FLAGS+['s','a','u','N0','n0','N1','n1','D0']
    for k in precise:
        np.testing.assert_array_equal(actual[k],ref[k])
    for k in NEW+['mstar']:
        np.testing.assert_allclose(actual[k],ref[k],atol=0.,rtol=1e-12)
    print(len(actual),len(precise),((actual[NEW]-ref[NEW])/ref[NEW]).abs().max())


if __name__=='__main__':
    check('SYNTHETIC')
    check('NEAR')
