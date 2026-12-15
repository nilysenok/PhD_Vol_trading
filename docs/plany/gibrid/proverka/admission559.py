from pathlib import Path
import pandas as pd,numpy as np
root=Path(__file__).parent
x=root/'early_559'
key=['branch','block','h','k']
def read(p):return pd.read_csv(p,float_precision='round_trip')
def keyed(p):return read(p).set_index(key,verify_integrity=True).sort_index()
v=keyed(x/'validation.csv')
y=keyed(root/'early_558/validation.csv')
pd.testing.assert_index_equal(v.index,y.index)
for col in ['n','names','zeros','control','v0']:
    np.testing.assert_allclose(v[col],y[col],rtol=1.e-12,atol=1.e-14)
v['prior']=y.model
v['length']=keyed(x/'run.csv').loss
assert v.length.notna().sum()==54
v['ok']=v.model.lt(v[['prior','length','unbounded','control','v0','diagonal']].min(axis=1))
v=v.reset_index()
split=['branch','h','k']
outside=v.block.str.len().eq(4)
z=v[outside].set_index(split)
z['quarters']=v[~outside].groupby(split).ok.mean()
d=read(x/'diagnostics.csv')
z['changed']=d.changed.gt(0).groupby([d[col] for col in split]).sum()
dec=read(x/'decomposition.csv').set_index(['branch','h','rule'])
z['personal']=[dec.loc[(b,h,'P'+str(k)),'personal']<dec.loc[(b,h,'I'),'personal'] for b,h,k in z.index]
p=read(x/'probability.csv')
assert p.groupby(split).ticker.nunique().eq(17).all()
z['brier_ok']=p.groupby(split).n.min().gt(0)
for k in ['brier_q','brier_p','brier_v']: z[k]=p.groupby(split)[k].mean()
z['brier_ok'] &= z.brier_p.lt(z[['brier_q','brier_v']].min(axis=1))
z['pass']=z.ok&z.quarters.ge(.75)&z.changed.ge(9)&z.personal&z.brier_ok
print(z[['model','prior','ok','quarters','changed','personal','brier_q','brier_p','brier_v','brier_ok','pass']].to_string())
print('admissions',z.groupby(['h','k'])['pass'].all().sum())
print(p.groupby(split)[['n','inactive','hits','raised','false','false_n','false_loss']].sum())
