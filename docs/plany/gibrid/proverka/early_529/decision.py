from pathlib import Path
import numpy as np
import pandas as pd
p=Path(__file__).parent
rows=pd.read_csv(p/'validation.csv')
ref=pd.read_csv(p.parent/'early_528/validation.csv').query('k==22')
keys=['branch','block','h']
x=rows.merge(ref[keys+['model']],on=keys,validate='many_to_one',suffixes=['','_528'])
x=x.merge(rows[rows.k.eq(5)][keys+['model']].rename(columns={'model':'p5'}),on=keys,validate='many_to_one')
x=x.merge(pd.read_csv(p/'unbounded.csv'),on=keys+['k'],validate='one_to_one')
np.testing.assert_allclose(x.v0,x.model_528,rtol=1e-12,atol=1e-14)
np.testing.assert_allclose(x.control,x.model_528,rtol=1e-12,atol=1e-14)
assert len(x)==162
print('PASS C=H528 P22')
accepted=[]
for (k,h),subset in x.groupby(['k','h']):
    accept=True
    for branch,q in subset.groupby('branch'):
        better=(q.model<q.control)&(q.model<q.diagonal)
        if k!=5:better &= q.model<q.p5
        inner=q.block.str.contains('Q')
        accept &= bool(better[~inner].item() and better[inner].mean()>.5)
        year=q[~inner].iloc[0]
        print(k,h,branch,'inner',better[inner].sum(),'/',inner.sum(),'outer',better[~inner].item(),'vs P5',year.model-year.p5,'unbounded - model',year.loss-year.model)
        if k==22 and h==1:
            assert better[inner].sum()==(1 if branch=='full' else 5)
            assert round(year.p5-year.model,6)==(.000609 if branch=='full' else .001199)
        if k==5 and h==1:assert better[inner].sum()==(2 if branch=='full' else 10)
        if h==22 and branch=='full':assert not better[~inner].item()
        if k==5 and h==22:assert round(year.loss-year.model,6)==(.027766 if branch=='full' else -.013633)
        if k==63 and h==1 and branch=='full':assert round(year.loss-year.model,5)==.26632
    if accept:accepted.append((k,h))
assert not accepted
cost=.2*(1.1-1-np.log(1.1))-.1*(1/1.1-1+np.log(1.1))
assert round(cost,5)==.00050
print('PASS K532 §17 and §20, simultaneous comparisons, no accepted task')
