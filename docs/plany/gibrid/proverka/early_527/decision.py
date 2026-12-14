from pathlib import Path
import numpy as np
import pandas as pd
p=Path(__file__).parent
rows=pd.read_csv(p/'validation.csv')
ref=pd.read_csv(p.parent/'early_525/validation.csv').query('k==22')
keys=['branch','block','h']
x=rows.merge(ref[keys+['control','model']],on=keys,validate='many_to_one',suffixes=['','_525'])
np.testing.assert_allclose(x.v0,x.control_525,rtol=1e-12,atol=1e-14)
np.testing.assert_allclose(x.control,x.model_525,rtol=1e-12,atol=1e-14)
print('PASS unchanged V0 and C = P22 525 in 162 rows')
accepted=[]
for (k,h),subset in x.groupby(['k','h']):
    accept=True
    for branch,q in subset.groupby('branch'):
        better=(q.model<q.control)&(q.model<q.diagonal)
        inner=q.block.str.contains('Q')
        accept &= bool(better[~inner].item() and better[inner].mean()>.5)
        print(k,h,branch,'inner',better[inner].sum(),'/',inner.sum(),'outer change vs C',q.model[~inner].item()-q.control[~inner].item(),'vs D',q.model[~inner].item()-q.diagonal[~inner].item())
    if accept:accepted.append((k,h))
print('K530.20',accepted)
diag=pd.read_csv(p/'diagnostics.csv')
keys=['branch','ticker','h']
ref=pd.read_csv(p.parent/'early_525/diagnostics.csv').query('k==22')
x=diag.merge(ref[keys+['gamma','n']],on=keys,validate='many_to_one',suffixes=['','_525'])
np.testing.assert_allclose(x.initial,x.gamma_525,rtol=1e-12,atol=1e-14)
np.testing.assert_array_equal(x.n,x.n_525)
assert diag[['gamma','initial','prior','equal']].abs().max().max()<=1
cost=.2*(1.05-1-np.log(1.05))-.1*(1/1.05-1+np.log(1.05))
print('K530.17',cost)
print('PASS counts initial slopes and gamma bounds')
