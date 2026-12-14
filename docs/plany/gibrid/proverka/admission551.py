"""K554 registered admission and the18early timing contrasts only."""
from pathlib import Path
import itertools
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1]
v=pd.read_csv(ROOT/'proverka/early_551/validation.csv',dtype={'block':str})
t=pd.read_csv(ROOT/'proverka/early_551/timing.csv').set_index(['branch','h','k']).sort_index()
d=pd.read_csv(ROOT/'proverka/early_551/diagnostics.csv').set_index(['branch','h','ticker','k']).sort_index()
previous=pd.read_csv(ROOT/'proverka/early_549/diagnostics.csv').set_index(['branch','h','ticker','k']).reindex(d.index)
np.testing.assert_array_equal(d.n_a,previous.n_a)
assert d.n_s.le(previous.n_s).all()
assert set(t.index)==set(itertools.product(('full','T2019'),(1,5,22),(5,22,63)))
for h in (1,5,22):
 for k in (5,22,63):
  admitted=True
  for branch,year in [('full','2016'),('T2019','2018')]:
   z=v.loc[v.branch.eq(branch)&v.h.eq(h)&v.k.eq(k)].copy()
   win=(z.model<z.control)&(z.model<z.v0)&(z.model<z.diagonal)
   external=z.block.eq(year);quarters=int(win[~external].sum());total=int((~external).sum())
   timing=t.loc[(branch,h,k)];assert timing.n==z.loc[external,'n'].item()
   diagnostic=d.loc[(branch,h,slice(None),k),:];names=int((diagnostic.raised+diagnostic.lowered>0).sum())
   good=bool(timing.own<0 and timing.advantage>0 and timing.mixed>0 and names>=9)
   extra=True
   if k==63:
    comparators=v.loc[v.branch.eq(branch)&v.block.eq(year)&v.h.eq(h)&v.k.isin([5,22])].model
    extra=bool((z.loc[external,'model'].item()<comparators).all())
   eligible=bool(win[external].item()) and quarters>=.75*total and good and extra
   admitted=admitted and eligible
   print(branch,h,k,'external',bool(win[external].item()),'quarters',quarters,total,'timing',good,'action_names',names,'P63-extra',extra,'admit',eligible)
  assert not admitted
print('PASS no h/k admits;18timing keys/counters exact;A mask retained,S subset;no extra full/T2019 opening')
