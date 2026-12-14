from pathlib import Path
import pandas as pd
p=Path(__file__).parent/'early_555'
d=pd.read_csv(p/'validation.csv')
d['ok']=d.model.lt(d[['control','v0','diagonal','unbounded']].min(axis=1))
key=['branch','h','k']
outer=d[d.block.str.len().eq(4)].set_index(key)
inner=d[d.block.str.len().gt(4)]
z=pd.read_csv(p/'diagnostics.csv')
decomp=pd.read_csv(p/'decomposition.csv').set_index(['branch','h','rule'])
outer['quarters']=inner.groupby(key).ok.mean()
outer['changed']=z.changed.gt(0).groupby([z[col] for col in key]).sum()
outer['personal']=[decomp.loc[(b,h,'P'+str(k)),'personal']<decomp.loc[(b,h,'I'),'personal'] for b,h,k in outer.index]
outer['p5']=[k==5 or outer.loc[(b,h,k),'model']<outer.loc[(b,h,5),'model'] for b,h,k in outer.index]
outer['admit']=outer.ok & outer.quarters.ge(.75)&outer.changed.ge(9)&outer.personal&outer.p5
print(outer[['model','control','v0','diagonal','unbounded','ok','quarters','changed','personal','p5','admit']].to_string())
print('admissions',outer.groupby(['h','k']).admit.all().sum())
print(pd.read_csv(p/'pair.csv').groupby(['branch','h'])[['n','grid','active','complete','both']].sum())
