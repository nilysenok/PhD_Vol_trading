"""K544 plus separately registered K544A; retain original count failure."""
import numpy as np
import pandas as pd
import compare541 as old
ROOT=old.ROOT
for name,key,count in [('validation',['branch','block','h','k'],162),('diagnostics',['branch','h','ticker','k'],306),('decomposition',['branch','h','rule'],30),('support',['branch','ticker'],34)]:
 assert len(old.audit(name,key))==count
keys=['branch','h','k','variant']
a=pd.read_csv(ROOT/'proverka/early_541/placebo.csv').set_index(keys).sort_index();b=pd.read_csv(ROOT/'early_541/placebo.csv').set_index(keys).sort_index()
pd.testing.assert_index_equal(a.index,b.index);assert len(a)==42
np.testing.assert_array_equal(a.n,b.n)
np.testing.assert_allclose(a[['model','personal']],b[['model','personal']],rtol=1e-12,atol=1e-14)
# Counts in both historical tables are checked against their own preserved rounded signs.
prec=pd.read_csv(ROOT/'proverka/PRECISION_SIGNS_541.csv');author=pd.read_csv(ROOT/'precision_541/signs.csv')
for p in (prec,author):
 for col in ('win','old_win'):p[col]=p[col].astype(str).str.lower().isin(['true','1'])
np.testing.assert_array_equal(a.names,prec.groupby(keys).old_win.sum().reindex(a.index))
np.testing.assert_array_equal(b.names,author.groupby(keys).old_win.sum().reindex(b.index))
counts=prec.groupby(keys).win.sum().reindex(a.index)
np.testing.assert_array_equal(counts,author.groupby(keys).win.sum().reindex(a.index))
assert set(a.index[a.names!=b.names])=={('full',1,22,'negative'),('full',5,22,'negative')}
print('PASS42 placebo values; archival names disagree in2preserved rows, independently reconciled by714K544A signs; no original count overwritten')
validation=pd.read_csv(ROOT/'proverka/early_541/validation.csv')
parts=pd.read_csv(ROOT/'proverka/early_541/decomposition.csv').set_index(['branch','h','rule'])
for h in (1,5,22):
 for k in (5,22,63):
  admissible=True
  for branch,year in [('full','2016'),('T2019','2018')]:
   z=validation.loc[validation.branch.eq(branch)&validation.h.eq(h)&validation.k.eq(k)]
   outer=z[z.block.astype(str).eq(year)].iloc[0];inner=z[~z.block.astype(str).eq(year)]
   n=int(inner.model.lt(inner[['control','diagonal']].min(axis=1)).sum())
   ok=outer.model<min(outer.control,outer.diagonal) and n>=.75*len(inner)
   pp=a.loc[(branch,h,k)];names=counts.loc[(branch,h,k)]
   ok=ok and bool((outer.model<pp.model).all()) and bool((names>=9).all())
   if k in (5,22):ok=ok and bool((parts.loc[(branch,h,f'P{k}'),'personal']<pp.personal).all())
   admissible=admissible and ok
   print(branch,h,k,'quarter wins',n,'/',len(inner),'branch admission',ok)
  assert not admissible
print('PASS no h/k admits under K544, including precise714signs, both outer years and3/4quarters; original strict count FAIL retained')
