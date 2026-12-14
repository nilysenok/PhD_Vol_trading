from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'proverka/early_554'; SRC=ROOT/'early_554'

def audit(name,keys):
    a,b=[pd.read_csv(d/f'{name}.csv').set_index(keys,verify_integrity=True).sort_index() for d in (OUT,SRC)]
    if name=='validation':
        ref=pd.read_csv(SRC/'unbounded.csv').set_index(keys,verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(ref.index,a.index)
        b['unbounded']=ref.loss
    pd.testing.assert_index_equal(a.index,b.index)
    assert set(a.columns)==set(b.columns)
    for col in a.columns:
        if col in ('n','names','zeros','available','changed','up','down'):
            np.testing.assert_array_equal(a[col],b[col])
        else:
            np.testing.assert_allclose(a[col],b[col],rtol=1e-12,atol=1e-14,equal_nan=True)
    print('PASS',len(a),name,'max',abs(a-b).max().max())
    return a

key=['branch','block','h','k']
d=audit('validation',key)
assert len(d)==162
prior=pd.read_csv(OUT.parent/'early_550/validation.csv').set_index(key).sort_index()
np.testing.assert_allclose(d.control,prior.control,rtol=1e-12,atol=1e-14)
for col in ['model','v0','diagonal','unbounded']:np.testing.assert_array_equal(d.control,d[col])
print('PASS 162 special controls equal D, no pair eligible')
z=audit('diagnostics',['branch','h','ticker','k'])
assert len(z)==306 and z.n.max()<22 and z.available.eq(0).all() and z.changed.eq(0).all()
assert len(audit('decomposition',['branch','h','rule']))==30
a=audit('lead',['branch','h'])
assert len(a)==6 and a[['open_beta','intra_beta']].isna().all().all()
key=['cut','h','ticker','model']
ours=pd.read_csv(OUT/'coef.csv').drop_duplicates().set_index(key,verify_integrity=True).sort_index()
primary=pd.read_csv(SRC/'COEF.csv').set_index(key,verify_integrity=True).sort_index()
pd.testing.assert_index_equal(ours.index,primary.index)
np.testing.assert_array_equal(ours.n,primary.n)
assert primary.n.max()==6 and primary.drop(columns='n').isna().all().all()
print('PASS',len(ours),'cold tasks',ours.n.groupby(level='cut').max().to_dict())
