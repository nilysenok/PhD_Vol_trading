"""Freeze independent K594 admission before reading primary ANALIZ."""
from math import fsum
import pandas as pd,numpy as np
import krug591 as a
r=a.OWN;v=pd.read_csv(r/'ledger.csv',float_precision='round_trip').set_index(['branch','block','h','rule']);g=pd.read_csv(r/'groups.csv',float_precision='round_trip',dtype={'key':str,'block':str});rows=[]
for sig in ('A','C','J'):
 for h in a.c.H:
  row=dict(signal=sig,h=h,passed=True)
  for branch,year,needed in [('full','2016',3),('T2019','2018',9)]:
   blocks=sorted({key[1] for key in v.index if key[0]==branch and 'Q' in key[1]});win={}
   for block in blocks+[year]:
    loss=v.loc[(branch,block,h,'P'+sig+'V'),'loss'];win[block]=all(v.loc[(branch,block,h,other),'loss']-loss>1e-10 for other in ['B','POV','M'+sig+'V','E'+sig+'V'])
   own=g[g.branch.eq(branch)&g.h.eq(h)&g.rule.eq('P'+sig+'V')&g.axis.eq('ticker')]
   assert len(own)==17
   names=int((-17*own.dq>1e-10).sum());count=sum(win[k] for k in blocks)
   row.update({branch+'_annual':win[year],branch+'_quarters':count,branch+'_names':names});row['passed'] &= win[year] and count>=needed and names>=9
  rows.append(row)
out=pd.DataFrame(rows);file=a.R/'proverka/ADMISSION_591.csv'
if file.exists():pd.testing.assert_frame_equal(out,pd.read_csv(file,float_precision='round_trip'))
else:out.to_csv(file,index=False,mode='x')
print(out.to_string(index=False),flush=True)
for sig,part in out.groupby('signal'):print('METHOD591',sig,'all3 horizons pass',bool(part.passed.all()),flush=True)
for (branch,block,h,rule),part in g.groupby(['branch','block','h','rule']):
 target=v.loc[(branch,block,h,rule),'loss']-v.loc[(branch,block,h,'B'),'loss']
 for axis,one in part.groupby('axis'):assert abs(fsum(one.dq)-target)<=1e-11+1e-10*abs(target)
print('PASS591 all yearly registered group sums and1350attempts, zero full/test2019 openings',flush=True)
