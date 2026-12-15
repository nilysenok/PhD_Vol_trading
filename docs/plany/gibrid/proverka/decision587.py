"""Registered K590 early h22 coverage and own T/V contrasts."""
from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
load=lambda n:pd.read_csv(p/'early_587'/(n+'.csv'),float_precision='round_trip')
a=pd.read_csv(p/'ADMISSION_587.csv');assert len(a)==9 and not a.passed.any()
b=load('bits');assert len(b)==34 and (b[['base','dup','rev']]>=0).all().all() and (b.dup<=b.base).all() and (b.rev<=b.base).all()
v,c=load('validation'),load('coef');records=[]
for row in v.loc[v.h.eq(22)&v.block.isin(['2016','2018'])].itertuples():
 q=c.loc[c.cut.eq(row.block+'-01-01')&c.h.eq(22)&c.k.eq(row.k)&c.model.eq('P')];cells=q[[f'b{i}' for i in range(4)]]
 z=dict(branch=row.branch,year=row.block,h=22,k=row.k,active_names=q.ticker.nunique(),inactive_names=17-q.ticker.nunique(),eligible=int(cells.sum().sum()),empty_active_cells=int(cells.eq(0).sum().sum()),P_minus_T=row.model-row.diagonal,P_minus_V=row.model-row.unbounded)
 records.append(z);print(z)
pd.DataFrame(records).to_csv(p/'COVERAGE_EARLY_587.csv',index=False,mode='x');print('PASS0/9; no personal improvement over F; inactive jobs separately enumerated')
