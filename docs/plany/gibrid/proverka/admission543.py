"""Registered K546 admission, no additional outcomes."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
v=pd.read_csv(ROOT/'proverka/early_543/validation.csv',dtype={'block':str})
old=pd.read_csv(ROOT/'proverka/early_541/validation.csv',dtype={'block':str}).query('k==5').set_index(['branch','block','h'])
p=pd.read_csv(ROOT/'proverka/early_543/decomposition.csv').set_index(['branch','h','rule'])
po=pd.read_csv(ROOT/'proverka/early_541/decomposition.csv').set_index(['branch','h','rule'])
d=pd.read_csv(ROOT/'proverka/early_543/diagnostics.csv').query('k==63').set_index(['branch','h','ticker']).sort_index()
for h in (1,5,22):
 for k in (5,22,63):
  admitted=True
  for branch,year in [('full','2016'),('T2019','2018')]:
   z=v.loc[v.branch.eq(branch)&v.h.eq(h)&v.k.eq(k)].copy()
   baseline=old.loc[[(branch,b,h) for b in z.block],'model'].to_numpy()
   win=(z.model<z.control)&(z.model<z.diagonal)&(z.model<baseline)
   external=z.block.eq(year);quarters=int(win[~external].sum());total=int((~external).sum())
   private=p.loc[(branch,h,f'P{k}'),'personal']<min(p.loc[(branch,h,'I'),'personal'],po.loc[(branch,h,'P5'),'personal'])
   episodes=int((d.loc[(branch,h),'episodes']>=22).sum())
   eligible=bool(win[external].item()) and quarters>=.75*total and bool(private) and (k!=63 or episodes>=9)
   admitted=admitted and eligible
   print(branch,h,k,'external',bool(win[external].item()),'quarters',quarters,total,'personal',bool(private),'episode_names',episodes,'admit',eligible)
  assert not admitted
print('PASS no h/k admits; criterion C,D,archived541P5,personal and22episodes unmodified')
