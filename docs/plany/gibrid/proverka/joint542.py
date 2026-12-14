"""Verify registered JOINT using the rowwise minimum directly."""
from pathlib import Path
import numpy as np
import pandas as pd
from compact519 import read
from krug542 import ROOT,DATA
d=pd.read_csv(ROOT/'deep_542/JOINT.csv').set_index(['k','period','h'],verify_integrity=True)
assert len(d)==18
for (k,period,h),row in d.iterrows():
    parts=[]
    for n in (540,541,542):
        rule=f'H{n}_P{k}'
        a=read(DATA/f'krug_{n}/{rule}_{period}_h{h}.parquet')
        base=a[['ticker','date','tp','rv','H152_P22']]
        if parts:pd.testing.assert_frame_equal(ref,base,check_exact=True)
        else:ref=base
        parts.append(a[rule].to_numpy())
    y=a.rv.to_numpy()[:,None]
    mat=np.column_stack([a.H152_P22,*parts])
    ratio=y/mat
    loss=ratio-np.log(ratio)-1
    weight=1/(17*a.groupby('ticker').ticker.transform('size').to_numpy())
    z0=weight@loss[:,0]
    zmin=weight@loss.min(axis=1)
    assert abs(z0-zmin-row.oracle)<1e-13
    daily=pd.DataFrame((loss[:,1:]-loss[:,:1])*weight[:,None]).groupby(a.date.to_numpy()).sum().corr()
    np.testing.assert_allclose(daily.to_numpy()[np.triu_indices(3,k=1)],row[['c12','c13','c23']].to_numpy(),rtol=1e-11,atol=1e-13)
    assert row.oracle<=row.ceiling+1e-14
    print(k,period,h,'base/min/difference',z0,zmin,z0-zmin)
print('PASS JOINT direct row minimum and correlations, 18 rows')
