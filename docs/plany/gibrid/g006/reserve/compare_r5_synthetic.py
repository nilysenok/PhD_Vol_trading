"""Cross-check only on common synthetic R5 fixtures."""
from pathlib import Path
import numpy as np
import pandas as pd
from personal_r5 import KEYS,FORECASTS,EXACT,LOGS,LEVELS,predict


def read(key,prefix):
    path = Path(__file__).resolve().parents[1]/'checks/r5'/f'{prefix}_{key}.csv'
    p = pd.read_csv(path,float_precision='round_trip')
    for f in ('date','tp'):
        if f in p:
            p[f] = pd.to_datetime(p[f])
    return p


def check(prefix):
    history,query,expected = map(lambda key: read(key,prefix),('HISTORY','QUERY','EXPECTED'))
    assert list(query.columns)==KEYS+FORECASTS
    names = read('NAMES',prefix).ticker.tolist()
    rows = []
    for q in (2,3,4):
        t = pd.Timestamp(2018,3*q-2,1)
        p = query[query.date.dt.quarter.eq(q)]
        if len(p):
            rows.append(predict(history,p,t,names))
    actual = pd.concat(rows,ignore_index=True).set_index(KEYS).sort_index()
    ref = expected.set_index(KEYS).sort_index()
    pd.testing.assert_index_equal(actual.index,ref.index)
    for k in EXACT:
        np.testing.assert_array_equal(actual[k],ref[k])
    for k in LEVELS:
        np.testing.assert_allclose(actual[k],ref[k],atol=0.,rtol=1.e-12)
    for k in LOGS:
        np.testing.assert_allclose(actual[k],ref[k],atol=1.e-10,rtol=0.)
    print(prefix,len(actual),len(EXACT),((actual[LEVELS]-ref[LEVELS])/ref[LEVELS]).abs().max().max(),
          (actual[LOGS]-ref[LOGS]).abs().max().max())


if __name__=='__main__':
    check('SYNTHETIC')
    check('NEAR')
