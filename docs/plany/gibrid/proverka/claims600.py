"""K603 manuscript numbers and their scientific scope, frozen independent outputs."""
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];P=R/'proverka'
def run():
 text=(R/'deep_600/ANALIZ.md').read_text();b=pd.read_csv(P/'blocks600.csv',float_precision='round_trip');b=b[b.block.isin(['2016','2018'])].set_index(['branch','signal']);names=pd.read_csv(P/'names600.csv',float_precision='round_trip');support=pd.read_csv(P/'support600.csv');decision=pd.read_csv(P/'DECISION600.csv').set_index(['branch','signal']);drop=pd.read_csv(P/'drop600.csv',float_precision='round_trip')
 def claim(x,literal):
  n=len(literal.split('.')[1]);assert f'{float(x):.{n}f}'==literal,(x,literal);assert literal.replace('.',',').replace('-','−') in text,literal
 for branch,signal,c,w,count,wins in [('full','P','0.000998','0.002849',8,0),('full','B','0.001710','0.002476',9,1),('full','J','-0.000253','0.000351',9,0),('T2019','P','-0.002610','0.000834',7,0),('T2019','B','-0.000905','0.013318',8,4),('T2019','J','0.000399','0.001535',9,2)]:
  x=b.loc[branch,signal];claim(x.center,c);claim(x.worst,w);assert x['count']==count and decision.loc[branch,signal].wins==wins
 assert b.worst.gt(1e-10).all() and b.center.lt(0).sum()==3
 z=names[names.branch.eq('T2019')&names.block.eq('2018')&names.signal.eq('B')];cd=np.mean(z.c*z.d);dd=np.mean(z.d*z.d);claim(cd,'0.008612');claim(dd,'0.018128');assert abs(2*cd-dd-b.loc['T2019','B'].center)<1e-11
 for branch,year,low in [('full','2016','AFLT'),('T2019','2018','MOEX')]:
  z=names[names.branch.eq(branch)&names.block.eq(year)&names.signal.eq('P')].set_index('ticker');assert z.gain.idxmax()=='MTLR' and z.gain.idxmin()==low
  z=names[names.branch.eq(branch)&names.block.eq(year)&names.signal.eq('J')].set_index('ticker');assert z.gain.idxmin()=='SBER'
 for branch,year,side,union,common in [('full','2016','past',250,239),('full','2016','future',252,252),('T2019','2018','past',252,252),('T2019','2018','future',254,254)]:
  z=support[support.branch.eq(branch)&support.block.eq(year)&support.side.eq(side)];assert z.union.eq(union).all() and z.common.eq(common).all()
 for branch,mins in [('full',['-0.00031','-0.00054','-0.00054']),('T2019',['-0.00439','-0.00164','-0.00030'])]:
  for signal,value in zip(('P','B','J'),mins):claim(b.loc[branch,signal].min_center,value)
 for branch,signal,lo,hi in [('full','P','-0.01806','0.00638'),('full','B','-0.01603','0.01224'),('full','J','-0.00167','0.00061'),('T2019','P','-0.02011','0.00467'),('T2019','B','-0.01656','0.00709'),('T2019','J','-0.00348','0.00250')]:claim(b.loc[branch,signal].lo,lo);claim(b.loc[branch,signal].hi,hi)
 assert b.lo.lt(0).all() and b.hi.gt(0).all() and b.min_other.gt(1e-10).all() and b.min_center.lt(0).all()
 for key,x in b[b.center.gt(0)].iterrows():
  q=drop[drop.branch.eq(key[0])&drop.signal.eq(key[1])];assert q.center.lt(0).any()
 assert not decision.passed.any() and len(decision)==6
 print('PASS600 every manuscript numeric claim,cd/d²,extreme names,date concentration,rounding;0/6conditions; no RV/QLIKE implications')
if __name__=='__main__':run()
