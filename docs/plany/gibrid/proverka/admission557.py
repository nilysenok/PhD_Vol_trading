"""K560 preregistered EARLY admission and economic explanation only."""
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1];r=ROOT/'proverka/early_557'
v=pd.read_csv(r/'validation.csv',dtype={'block':str},float_precision='round_trip')
d=pd.read_csv(r/'diagnostics.csv',float_precision='round_trip')
p=pd.read_csv(r/'decomposition.csv',float_precision='round_trip').set_index(['branch','h','rule'])
c=pd.read_csv(r/'calendar.csv',float_precision='round_trip')
m=pd.read_csv(r/'mechanism.csv',float_precision='round_trip')
rows=[];explanations=[]
for h in (1,5,22):
 for k in (5,22,63):
  admitted=True
  for branch,year in [('full','2016'),('T2019','2018')]:
   z=v.loc[v.branch.eq(branch)&v.h.eq(h)&v.k.eq(k)].copy()
   win=(z.model<z.control)&(z.model<z.diagonal)&(z.model<z.unbounded)
   if k in (22,63):win&=z.model<z.v0
   if k==63:
    p22=v.loc[v.branch.eq(branch)&v.h.eq(h)&v.k.eq(22)].set_index('block').model
    win&=z.model.to_numpy()<p22.reindex(z.block).to_numpy()
   ext=z.block.eq(year);quarters=int(win[~ext].sum());total=int((~ext).sum());diag=d[d.branch.eq(branch)&d.h.eq(h)&d.k.eq(k)]
   personal=p.loc[(branch,h,f'P{k}'),'personal']-p.loc[(branch,h,'I'),'personal'];changed=int(diag.changed.gt(0).sum());cal=c[c.branch.eq(branch)&c.h.eq(h)]
   brier=bool(cal.brier_p.mean()<cal.brier_q.mean() and cal.brier_p.mean()<cal.brier_f0.mean())
   eligible=bool(win[ext].item()) and quarters>=.75*total and personal<0 and changed>=9 and (k!=63 or brier)
   admitted=admitted and eligible
   rows.append(dict(branch=branch,h=h,k=k,external=bool(win[ext].item()),quarters=quarters,total=total,personal=personal,changed_names=changed,brier=brier,admit=eligible))
  assert not admitted
 for branch in ('full','T2019'):
  q=m[m.branch.eq(branch)&m.h.eq(h)];means=q[['uc','ec','reverse']].mean();n=int(q[['uc','ec','reverse']].notna().all(axis=1).sum());good=bool(n>0 and means.gt(0).all())
  cal=c[c.branch.eq(branch)&c.h.eq(h)]
  explanations.append(dict(branch=branch,h=h,months=n,uc=means.uc,ec=means.ec,reverse=means.reverse,economic=good,qx=int(cal.qx.sum()),px=int(cal.px.sum()),false=int(cal.false.sum())))
a=pd.DataFrame(rows);e=pd.DataFrame(explanations);a.to_csv(ROOT/'proverka/ADMISSION_557.csv',index=False);e.to_csv(ROOT/'proverka/MECHANISM_557.csv',index=False)
print(a.to_string(index=False));print(e.to_string(index=False));print('PASS independent admission rules; no pair admits; empty economic groups do not pass')
