from pathlib import Path
import numpy as np
import pandas as pd
p=Path(__file__).parent
rows=pd.read_csv(p/'validation.csv')
ref=pd.read_csv(p.parent/'early_522/validation.csv').query('k==5')
keys=['branch','block','h']
x=rows.merge(ref[keys+['model']],on=keys,validate='many_to_one',suffixes=['','_522'])
np.testing.assert_allclose(x.control,x.model_522,rtol=1e-12,atol=1e-14)
print('PASS C=H522_P5 before mixture in all blocks')
for (k,h),subset in x.groupby(['k','h']):
    accept=True
    for branch,q in subset.groupby('branch'):
        better=(q.model<q.control)&(q.model<q.diagonal)
        inner=q.block.str.contains('Q')
        accept &= bool(better[~inner].item() and better[inner].mean()>.5)
        print(k,h,branch,'inner',better[inner].sum(),'/',inner.sum(),'outer',better[~inner].item())
    print('K526.20',k,h,accept)
diag=pd.read_csv(p/'diagnostics.csv')
assert (diag.up+diag.down<=diag.available).all() and (diag.available<=diag.n).all()
assert (diag.loc[diag.available.eq(0),'cross']==0.).all()
assert round(.05*(1/1.2-1.2+2*np.log(1.2)),5)==-.00010
print('PASS K526.17, counts and zeros')
