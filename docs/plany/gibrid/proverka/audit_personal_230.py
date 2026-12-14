"""Independent diagnostic of actual per-paper weights, not new forecasts."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked230',Path(__file__).with_name('krugi228_230.py'))
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

def describe(p):
 rows=[]
 for ticker,g in p.groupby('ticker'):
  delta=abs(g.Wnew-g.w)
  row=dict(ticker=ticker,N=len(g),w=g.w.mean(),Wnew=g.Wnew.mean(),abs_delta=delta.mean(),active=g.w.ne(0).mean(),active_new=g.Wnew.ne(0).mean(),changed=delta.gt(1e-12).mean(),C=g.C.mean(),std_C=g.C.std(ddof=0))
  for bit,name in [(1,'jump'),(2,'volume'),(4,'dividend')]:
   mask=(g.state.to_numpy(int)&bit)>0
   row['N_'+name]=int(mask.sum());row['C_'+name]=float(g.C[mask].mean()) if mask.any() else np.nan
  rows.append(row)
 papers=pd.DataFrame(rows).set_index('ticker').sort_index()
 summary=dict(w_min=papers.w.min(),w_max=papers.w.max(),new_min=papers.Wnew.min(),new_max=papers.Wnew.max(),abs_delta=float(abs(p.Wnew-p.w).mean()),papers=int(papers.changed.gt(0).sum()))
 return papers,summary

def audit():
 root=a.ROOT/'audit_personal_230';summary=pd.read_csv(root/'summary.csv').set_index(['period','h']);papers=pd.read_csv(root/'papers.csv').set_index(['period','h','ticker'])
 checked=0;maximum=0.
 for period in ('full','T2019','extended'):
  for h in (1,5,22):
   p=a.old.frozen(period,h).copy();S,d,u,W=a.update(p,p,230,22);p['Wnew']=W
   saved=pd.read_parquet(a.DATA/f'krug_230/H230_P22_{period}_h{h}.parquet')
   pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],saved[['ticker','date','tp','rv']],check_exact=True)
   for col in ('w','Wnew','C','state'):
    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14);checked+=len(p)
   for weight,target in [(p.w.to_numpy(),p[a.BASE].to_numpy()),(W,saved.H230_P22.to_numpy())]:
    contributions=np.column_stack([p.C*p.M*weight*p.f_harj,p.C*p.M*(1-weight)*p.L,p.C*p.D])
    np.testing.assert_allclose(contributions.sum(axis=1),target,rtol=1e-12,atol=1e-14);checked+=len(p)
   own,total=describe(p);stored=papers.loc[(period,h)].sort_index()
   pd.testing.assert_index_equal(own.index,stored.index)
   np.testing.assert_allclose(own.to_numpy(),stored[own.columns].to_numpy(),rtol=1e-12,atol=1e-14,equal_nan=True)
   for col,value in total.items():
    np.testing.assert_allclose(value,summary.loc[(period,h),col],rtol=1e-12,atol=1e-14)
    maximum=max(maximum,abs(value-summary.loc[(period,h),col]))
   print('PASS personal',period,h,flush=True)
 assert len(summary)==9 and len(papers)==153
 print('PASS',checked,'weight/contribution comparisons, 9 summaries, 153 papers; max summary difference',maximum,flush=True)

if __name__=='__main__':audit()
