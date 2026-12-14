import pandas as pd
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(path):
    return pd.read_csv(path,dtype={'end':str,'cut':str},float_precision='round_trip')
key=['end','cut','h','ticker']
a=pd.concat([read(ROOT/'proverka/early_547/transfer.csv'),read(ROOT/'proverka/TRANSFER_547.csv')]).set_index(key,verify_integrity=True).sort_index()
b=read(ROOT/'precision_547/transfer.csv').set_index(key,verify_integrity=True).sort_index()
assert len(a)==len(b)==95*51
pd.testing.assert_index_equal(a.index,b.index)
np.testing.assert_array_equal(a['mask'],b['mask'])
np.testing.assert_array_equal(a.accepted,b.gain.lt(-1e-12))
bad=[]
for col in ('gamma','gain'):
    diff=(a[col]-b[col]).abs()
    print(col,'max deviation',diff.max(),'outside strict numeric threshold',(diff>1e-14+1e-12*b[col].abs()).sum())
    mask=diff>1e-14+1e-12*b[col].abs()
    bad.append(pd.DataFrame(dict(what=col,own=a[col],reported=b[col],delta=diff,limit=1e-14+1e-12*b[col].abs()))[mask])
print(len(a),'matched',a.matched.sum(),'accepted',a.accepted.sum(),'minimum margin B',abs(a.loc[a.matched,'gain']+1e-12).min())
z=pd.concat([read(ROOT/'proverka/early_547/solves.csv'),read(ROOT/'proverka/INDEPENDENT_SOLVES_547.csv')]).set_index(key,verify_integrity=True).sort_index()
pd.testing.assert_index_equal(a.index,z.index)
print(z[['pg','pg_w','pg0']].max())
print('PASS decisions and supports')
bad=pd.concat(bad);bad.to_csv(ROOT/'proverka/TRANSFER_EXCEED_547.csv')
assert bad.empty
