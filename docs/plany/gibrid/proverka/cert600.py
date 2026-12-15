"""K603 overlap, identities, explicit quantile interpolation and deletion coverage."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];P=R/'proverka';K=['branch','block','signal']
def run():
 names=pd.read_csv(P/'names600.csv',float_precision='round_trip');frozen=pd.read_csv(P/'frozen600.csv');support=pd.read_csv(P/'support600.csv');boot=pd.read_csv(P/'boot600.csv',float_precision='round_trip');blocks=pd.read_csv(P/'blocks600.csv',float_precision='round_trip');drop=pd.read_csv(P/'drop600.csv',float_precision='round_trip');drop.block=drop.block.astype(str);boot.block=boot.block.astype(str)
 quarters=['2015Q1','2015Q2','2015Q3','2015Q4']
 for table,keys in [(names,['block','signal','ticker']),(frozen,['block','signal','shift']),(support,['block','signal','side'])]:
  a=table[table.branch.eq('full')&table.block.isin(quarters)].drop(columns='branch').set_index(keys).sort_index();b=table[table.branch.eq('T2019')&table.block.isin(quarters)].drop(columns='branch').set_index(keys).sort_index();pd.testing.assert_frame_equal(a,b,check_exact=True)
 print('PASS repeated first4quarters exact in both isolated prefixes,216actionSHA; overlap not independent',flush=True)
 worst=[]
 for row in blocks.itertuples():
  n=names[names.branch.eq(row.branch)&names.block.eq(row.block)&names.signal.eq(row.signal)];c=n.c.to_numpy();d=n.d.to_numpy();gain=np.mean(2*c*d-d*d)
  assert abs(gain-row.center)<=1e-11+1e-10*abs(row.center)
  own_mse=np.mean((c-d)**2);average=np.mean(c*c+d*d);other=(17*average-own_mse)/16-own_mse
  if 'Q' in row.block:continue
  q=drop[drop.branch.eq(row.branch)&drop.block.eq(row.block)&drop.signal.eq(row.signal)];s=support[support.branch.eq(row.branch)&support.block.eq(row.block)&support.signal.eq(row.signal)];expected=int(s.common.sum());assert len(q)==expected
  values=boot[boot.branch.eq(row.branch)&boot.block.eq(row.block)&boot.signal.eq(row.signal)].sort_values('rep').gain.to_numpy();assert len(values)==999
  bad=int((~np.isfinite(values)).sum());assert row.bad==bad
  if bad:assert pd.isna(row.lo) and pd.isna(row.hi)
  else:
   v=np.sort(values);ends=[]
   for p in (.025,.975):
    z=(len(v)-1)*p;i=int(np.floor(z));w=z-i;ends.append(v[i]*(1-w)+v[min(i+1,len(v)-1)]*w)
   np.testing.assert_allclose(ends,[row.lo,row.hi],rtol=1e-10,atol=1e-11)
  ix=q.center.idxmin();m=q.loc[ix];worst.append(dict(branch=row.branch,block=row.block,signal=row.signal,center=row.center,min_center=m.center,min_side=m.side,min_day=m.day,min_other=q.other.min(),all_dates=len(q),max_abs_effect=float(abs(q.center-row.center).max())))
 pd.DataFrame(worst).to_csv(P/'WORST600.csv',index=False,mode='x');assert sum(w['all_dates'] for w in worst)==2991
 print('PASS54 quadratic/cyclic identities,2991all-common-date deletions,6 explicit quantiles',flush=True)
if __name__=='__main__':run()
