"""K600A technical repeat. Only archived outputs, not the lost in-memory run."""
from pathlib import Path
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
A=D.parent/'early_597';R=D.parent/'early_597_replay'
def read(p):return pd.read_csv(p,float_precision='round_trip',dtype={'block':str})
a=read(A/'ledger.csv');r=read(R/'ledger.csv');s=read(R/'hashes.csv')
assert len(a)==702 and len(r)==9 and len(s)==13
assert set(a.iloc[:13].block)=={'2015Q1'} and set(a.iloc[:13].branch)=={'full'} and set(a.iloc[:13].h)=={1}
pd.testing.assert_frame_equal(a.iloc[:13][['rule','sha256']],s,check_exact=True)
pd.testing.assert_frame_equal(a.iloc[:9],r,check_exact=True)
for k in ('loss','rmse','mae'):assert a[k].values[:9].tobytes()==r[k].values.tobytes()
print('13 restored SHA + 9 restored metrics identical to final ledger, 9th',r.iloc[-1].rule)
assert r.iloc[-1].rule=='V'
b=read(D/'ledger597.csv').iloc[:13]
assert b.rule.equals(s.rule)
pd.testing.assert_frame_equal(a.iloc[:13].drop(columns='sha256'),b,rtol=1e-10,atol=1e-11)
print('Independent K600 recomputation of all 13 in tolerance. Attempts',len(a)+len(s),'distinct rule-block-h combinations',len(a))
print('PASS')
