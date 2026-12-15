"""K589 independent early contrasts and support, before opening evaluation."""
from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
load=lambda f:pd.read_csv(p/'early_586'/(f+'.csv'),float_precision='round_trip')
ad=pd.read_csv(p/'ADMISSION_586.csv')
assert not ad.passed.any() and not ad.full_personal.any() and not ad.T2019_personal.any()
assert ad.full_quarters.max()==0 and ad.T2019_quarters.max()==1
assert not ad.full_annual.any() and not ad.T2019_annual.any()
b=load('bits');assert len(b)==34 and not b.invalid.any()
v=load('validation');c=load('coef')
for i in v[(v.h==22)&v.block.isin(['2016','2018'])].itertuples():
 a=c[c.cut.eq(i.block+'-01-01')&c.h.eq(22)&c.k.eq(i.k)&c.model.eq('P')];cells=a[['b0','b1','b2','b3']]
 assert cells.sum().sum()=={'2016':4912,'2018':13478}[i.block] and not cells.eq(0).any().any()
 print(i.block,i.k,'n',cells.sum().sum(),'empty',cells.eq(0).sum().sum(),'P-T',round(i.model-i.diagonal,6),'P-V',round(i.model-i.unbounded,6))
print('PASS 0/9, no personal gain vs F, 0/4 and 1/12 maxima')
