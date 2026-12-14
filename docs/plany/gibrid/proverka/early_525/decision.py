from pathlib import Path
import numpy as np
import pandas as pd
p=Path(__file__).parent
rows=pd.read_csv(p/'validation.csv')
ref=pd.read_csv(p.parent/'early_519/validation.csv')
keys=['branch','block','h','k']
x=rows.merge(ref[keys+['control']],on=keys,validate='one_to_one',suffixes=['','_519'])
np.testing.assert_allclose(x.control,x.control_519,rtol=1e-12,atol=1e-14)
print('PASS unchanged V0 in 162 rows')
accepted=[]
for (k,h),subset in x.groupby(['k','h']):
    accept=True
    for branch,q in subset.groupby('branch'):
        better=q.model<q.control
        inner=q.block.str.contains('Q')
        accept &= bool(better[~inner].item() and better[inner].mean()>.5)
        if k==63:
            p5=x[(x.h==h)&(x.k==5)&(x.branch==branch)&~x.block.str.contains('Q')]
            accept &= q.model[~inner].item()<p5.model.item()
        print(k,h,branch,'inner',better[inner].sum(),'/',inner.sum(),'outer change',q.model[~inner].item()-q.control[~inner].item())
    if accept:accepted.append((k,h))
assert accepted==[(22,5),(22,22)]
print('K528.20',accepted)
diag=pd.read_csv(p/'diagnostics.csv')
assert (diag.changed<=diag.available).all() and (diag.available>=0).all()
assert diag.gamma.abs().max()<=1
cost=.2*(1.1-1-np.log(1.1))-.1*(1/1.1-1+np.log(1.1))
assert round(cost,5)==.00050
print('PASS K528.17, counts and gamma bounds',cost)
