from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
import sys
OUT=ROOT/('proverka/early_replay_556' if '--replay' in sys.argv else 'proverka/early_556'); SRC=ROOT/'early_556'

def audit(name,keys):
    a,b=[pd.read_csv(d/f'{name}.csv').set_index(keys,verify_integrity=True).sort_index() for d in (OUT,SRC)]
    if name=='validation':
        ref=pd.read_csv(SRC/'unbounded.csv').set_index(keys,verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(ref.index,a.index)
        b['unbounded']=ref.loss
    pd.testing.assert_index_equal(a.index,b.index)
    assert set(a.columns)==set(b.columns)
    for col in a.columns:
        if col=="pg":
            assert a.pg.le(1e-9).all() and b.pg.le(1e-9).all()
            print("pg maximum",a.pg.max(),b.pg.max())
            continue
        if col in ('n','names','zeros','available','changed','up','down'):
            np.testing.assert_array_equal(a[col],b[col])
        else:
            np.testing.assert_allclose(a[col],b[col],rtol=1e-12,atol=1e-14,equal_nan=True)
    print('PASS',len(a),name,'max',abs(a-b).max().max())
    return a

key=['branch','block','h','k']
d=audit('validation',key)
assert len(d)==162
prior=pd.read_csv(OUT.parent/'early_555/validation.csv').set_index(key).sort_index()
np.testing.assert_allclose(d.control,prior.control,rtol=1e-12,atol=1e-14)
z=audit('diagnostics',['branch','h','ticker','k'])
assert len(z)==306
assert len(audit('decomposition',['branch','h','rule']))==30
a=audit('stability',['branch','h','ticker'])
assert len(a)==102
key=['cut','h','ticker','model']
ours=pd.read_csv(OUT/'coef.csv',float_precision='round_trip').drop_duplicates().set_index(key,verify_integrity=True).sort_index()
primary=pd.read_csv(SRC/'COEF.csv',float_precision='round_trip').set_index(key,verify_integrity=True).sort_index()
pd.testing.assert_index_equal(ours.index,primary.index)
np.testing.assert_array_equal(ours.n,primary.n)
assert primary[primary.n.lt(22)].drop(columns='n').isna().all().all()
np.testing.assert_array_equal(ours.isna().sort_index(axis=1),primary.isna().sort_index(axis=1))
for f in (ours,primary):
    assert f[f.n.ge(22)].pg.le(1e-9).all()
    assert f.filter(regex='^b').abs().fillna(0.).le(1).all().all()
print('PASS',len(ours),'tasks',ours.n.ge(22).sum(),'active','beta gap',abs(ours-primary).filter(regex='^b').max().max())
if (OUT/'cert.csv').exists():
    cert=pd.read_csv(OUT/'cert.csv').drop_duplicates(key).set_index(key).sort_index()
    pd.testing.assert_index_equal(cert.index,ours[ours.n.ge(22)].index)
    assert cert.checked.le(1.e-9).all()
    print('PASS primary KKT',cert.checked.max())
for col in ['c','m']:
    x=abs(ours[col]-primary[col])
    print(col,'maximum',x.max(),'outside relative tolerance',sum(x>1e-14+1e-12*abs(primary[col])))
    assert x.max()<1.e-9
def index_frame(path):
    return pd.read_csv(path).set_index(['branch','h','ticker'],verify_integrity=True).sort_index()
pair=index_frame(ROOT/'proverka/early_555/pair.csv')
np.testing.assert_array_equal(pair[['n','active']],a[['n','active']])
print('Same personal activity as 555')
