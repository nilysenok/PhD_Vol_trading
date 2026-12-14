"""Mutual synthetic checks, reading only synthetic inputs."""
from pathlib import Path
from decimal import Decimal as D, localcontext
import numpy as np
import pandas as pd
from factors_r6 import QUERY,NAMES,RAW,predict


def read(key,prefix):
    path = Path(__file__).resolve().parents[1]/'checks/r6'/f'{prefix}_{key}.csv'
    p = pd.read_csv(path,float_precision='round_trip')
    for f in ('date','tp'):
        if f in p:
            p[f] = pd.to_datetime(p[f])
    return p


def check(prefix):
    history,query,expected = map(lambda key: read(key,prefix),('HISTORY','QUERY','EXPECTED'))
    assert list(query.columns)==QUERY
    names = read('NAMES',prefix).ticker.tolist()
    rows,cells = [],[]
    for q in (2,3,4):
        t = pd.Timestamp(2018,3*q-2,1)
        p = query[query.date.dt.quarter.eq(q)]
        if len(p):
            b,c,_ = predict(history,p,t,names)
            rows.append(b)
            cells.extend(dict(quarter=q,**row) for row in c.values())
    actual = pd.concat(rows,ignore_index=True).set_index(QUERY[:2]).sort_index()
    ref = expected.set_index(QUERY[:2]).sort_index()
    pd.testing.assert_index_equal(actual.index,ref.index)
    for k in ['s','n_is','rectangle']:
        np.testing.assert_array_equal(actual[k],ref[k])
    cols = ['lower','upper']+NAMES+RAW
    for k in cols:
        np.testing.assert_allclose(actual[k].astype(float),ref[k],atol=0.,rtol=1.e-12)
    np.testing.assert_allclose(actual.a.astype(float),ref.a,atol=1.e-10,rtol=0.)
    directory = Path(__file__).resolve().parents[1]/'checks/r6'
    keys = ['quarter','ticker','s']
    c1 = pd.DataFrame(cells).set_index(keys).sort_index()
    c2 = pd.read_csv(directory/f'{prefix}_CELLS.csv',converters={k:D for k in NAMES+['a']})
    c2 = c2.set_index(keys).sort_index()
    pd.testing.assert_index_equal(c1.index,c2.index)
    for k in ('n_is','rectangle','w'):
        np.testing.assert_array_equal(c1[k],c2[k])
    with localcontext() as ctx:
        ctx.prec = 110
        max_error = max(abs(x-y) for k in NAMES+['a'] for x,y in zip(c1[k],c2[k]))
        assert max_error<D('1e-65')
        print('cells',len(c1),max_error)
    print(prefix,len(actual),((actual[cols].astype(float)-ref[cols])/ref[cols]).abs().max().max(),
          (actual.a.astype(float)-ref.a).abs().max())


if __name__=='__main__':
    check('SYNTHETIC')
    check('NEAR')
