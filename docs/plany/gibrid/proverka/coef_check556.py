"""Round-trip check against saved independent weights in isolated prefixes."""
import pandas as pd
import numpy as np
from pathlib import Path
src=Path(__file__).parent
keys=['cut','h','ticker','model']
slots=['b'+str(j) for j in range(42)]
def read(f):return pd.read_csv(f,float_precision='round_trip')
f=read(src/'COEF_556.csv')
j=0
for period in ('full','T2019','extended'):
    old=read(src/'fit_556'/(period+'.csv'))
    n=len(old)
    a=old.set_index(keys,verify_integrity=True).sort_index()
    b=f.iloc[j:j+n].set_index(keys,verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(a.index,b.index)
    np.testing.assert_array_equal(a[slots],b[slots])
    np.testing.assert_array_equal(a.n,b.n)
    print('PASS unchanged independent optimum',period,n)
    j+=n
assert j==len(f)
a=read(src/'fit_556/extended.csv').set_index(keys,verify_integrity=True).sort_index()
for period in ('full','T2019'):
    b=read(src/f'fit_556/{period}.csv').set_index(keys,verify_integrity=True).sort_index()
    common=a.index.intersection(b.index)
    assert len(common)==len(b)
    pd.testing.assert_frame_equal(a.loc[common],b.loc[common],check_exact=True)
    print('PASS identical solutions on shared cutoffs',period,len(common))
