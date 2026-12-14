"""K553 section 20, early blocks only."""
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent/'early_550'
key=['branch','h','k']
d=pd.read_csv(root/'validation.csv')
d['beats']=d.model<d[['control','v0','diagonal']].min(axis=1)
d['year']=d.block.str.len().eq(4)
z=pd.read_csv(root/'diagnostics.csv')
a=pd.read_csv(root/'transfer.csv')
assert len(a)==288 and a.groupby(key)['shift'].nunique().eq(16).all()
assert a.changed_names.between(0,17).all()
outer=d[d.year].set_index(key)
outer['quarter']=d[~d.year].groupby(key).beats.mean()
outer['moved']=a.groupby(key).m17.mean()
outer['contrast']=outer.model-outer.moved
outer['changed']=z.changed.gt(0).groupby([z[col] for col in key]).sum()
outer['distinct']=z.groupby(key).j.nunique()
outer['previous']=True
for k,ref in [(22,5),(63,22)]:
    sel=outer.index.get_level_values('k')==k
    outer.loc[sel,'previous']=(outer.xs(k,level='k').model<outer.xs(ref,level='k').model).to_numpy()
outer['pass']=outer.beats & outer.quarter.ge(.75)&outer.contrast.lt(0)&outer.changed.ge(9)&outer.previous
print(outer[['model','beats','quarter','contrast','changed','distinct','previous','pass']].to_string())
print('both',outer.groupby(['h','k'])['pass'].all().sum())
for ix,b in a.groupby(key):
    if b.changed_names.eq(0).all():
        assert b.changed_rows.eq(0).all()
        np.testing.assert_allclose(b.m17,outer.loc[ix,'model'],rtol=1e-12,atol=1e-14)
print('avg over 16 changes',a.changed_names.min(),a.changed_names.max(),a.changed_rows.min(),a.changed_rows.max())
