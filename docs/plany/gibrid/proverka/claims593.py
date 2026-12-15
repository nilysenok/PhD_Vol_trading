"""Independent numerical claims of K596 ANALIZ from frozen own aggregates."""
from pathlib import Path
import pandas as pd,numpy as np
R=Path(__file__).resolve().parents[1];P=R/'proverka'
def run():
 text=(R/'deep_593/ANALIZ.md').read_text();norm=' '.join(text.split())
 def claim(x,literal):
  digits=len(literal.split('.')[1]);assert f'{float(x):.{digits}f}'==literal,(x,literal)
  assert literal.replace('.',',').replace('-','−') in text,literal
 for year,late,good in [(2016,1229,9701),(2018,1605,17927)]:
  z=pd.read_csv(P/f'states593_{year}.csv');assert z.reason.eq('not_first').sum()==late and z.geometry.sum()==good
 metrics=pd.read_csv(P/'METRICS593_SEPARATE.csv',float_precision='round_trip').set_index(['branch','block','h','rule']);effect=pd.read_csv(P/'EFFECT593_SEPARATE.csv',float_precision='round_trip').set_index(['branch','block','h','rule']);groups=pd.read_csv(P/'groups593.csv',dtype={'key':str},float_precision='round_trip');groups.branch=groups.branch.replace({'test':'T2019'});groups.block=groups.block.astype(str)
 params=pd.read_csv(P/'params593.csv',float_precision='round_trip');params.branch=params.branch.replace({'test':'T2019'})
 for b,y,n,uses in [('full','2016',3910,[2752,2988,2955]),('T2019','2018',3944,[2930,3249,3212])]:
  for k,use in enumerate(uses,1):z=effect.loc[b,y,22,f'L{k}'];assert z.n==n and z.use==use
  vals=['0.333242','0.365048','0.365049','0.365131','0.364980','0.365049','0.365046','0.365712','0.364989'] if b=='full' else ['0.501598','0.478087','0.478090','0.478508','0.478551','0.478088','0.478090','0.478142','0.478128']
  for rule,literal in zip(['B','R','T','L1','D1','L2','D2','L3','D3'],vals):claim(metrics.loc[b,y,22,rule].loss,literal)
  for k in (1,2,3):assert effect.loc[b,y,22,f'L{k}'].dq>0
  for h in (1,5,22):
   z=metrics.loc[b,y,h];assert (z.loc['R','loss']<z.loc['B','loss'])==(h==1 or b=='T2019');assert effect.loc[b,y,h,'L3'].dq>0
  if b=='full':assert effect.loc[b,y,22,'D1'].dq<0 and effect.loc[b,y,22,'D2'].dq<0
  for k,names,months in [(1,6 if b=='full' else 10,4 if b=='full' else 7),(2,8 if b=='full' else 9,6 if b=='full' else 7),(3,3 if b=='full' else 8,1 if b=='full' else 5)]:
   z=groups[groups.branch.eq(b)&groups.block.eq(y)&groups.h.eq(22)&groups.rule.eq(f'L{k}')];assert z[z.axis.eq('ticker')].dp.lt(-1e-10/17).sum()==names;assert z[z.axis.eq('month_s')].dp.lt(0).sum()==months
   if k==3:assert z[z.axis.eq('t')].dp.gt(0).all()
  z=params[params.branch.eq(b)&params.cut.eq(y+'-01-01')&params.h.eq(22)]
  claim(z[z.rule.eq('L2')].b0.iloc[0],'0.01129' if b=='full' else '0.01420');claim(z[z.rule.eq('L3')].b0.iloc[0],'-0.04155' if b=='full' else '-0.00313')
  errors={'B':['4.848919','2.863923'],'L2':['5.522506','3.750580'],'L3':['5.534587','3.762955']} if b=='full' else {'B':['8.275840','3.056512'],'L2':['8.402645','3.379459'],'L3':['8.403055','3.380064']}
  for rule,(rmse,mae) in errors.items():claim(metrics.loc[b,y,22,rule].rmse*1e4,rmse);claim(metrics.loc[b,y,22,rule].mae*1e4,mae)
 z=groups[groups.branch.eq('T2019')&groups.block.eq('2018')&groups.h.eq(22)&groups.rule.eq('L1')]
 march=z[z.axis.eq('month_s')&z.key.eq('2018-03')].dp.iloc[0];claim(march,'0.000578');claim(effect.loc['T2019','2018',22,'L1'].dq,'0.000420');claim(z[z.axis.eq('ticker')&z.key.eq('MTLR')].dp.iloc[0],'0.000421');assert march>effect.loc['T2019','2018',22,'L1'].dq
 for b,y in [('full','2016'),('T2019','2018')]:
  q=groups[groups.branch.eq(b)&groups.block.eq(y)&groups.h.eq(22)&groups.rule.eq('L1')&groups.axis.eq('t')].set_index('key')
  if b=='T2019':assert q.dp.gt(0).all()
  else:assert q.loc['1'].dp<0
 assert -8.2e-5<effect.loc['full','2016',5,'L1'].dq<0 and -8.2e-5<effect.loc['T2019','2018',1,'L1'].dq<0 and effect.loc['T2019','2018',5,'L1'].dq>0 and effect.loc['full','2016',1,'L1'].dq>0
 decision=pd.read_csv(P/'DECISION593.csv');assert not decision.passed.any();assert len(decision[decision.outer])==1;row=decision[decision.outer].iloc[0];assert row.branch=='T2019' and row.h==1 and row.signal==2 and row.wins==1
 assert len(metrics)==486 and len(pd.read_csv(R/'early_593_replay/ledger.csv'))==27
 print('PASS593 all numerical ANALIZ claims, effect signs/support/metrics/criteria; replay is reconstruction of lost RAM, not original byte evidence')
if __name__=='__main__':run()
