"""Registered K519 early/final prose and P63 comparisons only."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'


def audit():
 text=(ROOT/'deep_516/ANALIZ.md').read_text();s=pd.read_csv(ROOT/'deep_516/SUMMARY.csv').set_index(['rule','period','h']);g=pd.read_csv(ROOT/'deep_516/GROUPS.csv',dtype={'key':str});score=pd.read_csv(ROOT/'krug_516/REZ.csv').set_index(['period','h','pravilo']);dm=pd.read_csv(ROOT/'krug_516/ZNACH.csv').set_index(['period','h','pravilo'])
 def token(value,precision):assert f'{value:.{precision}f}'.replace('.',',').replace('-','−') in text,(value,precision)
 flags=pd.read_csv(ROOT/'proverka/early_516/CRITERIA.csv');passed=flags.loc[flags.passes_20,['h','k']]
 assert passed.to_records(index=False).tolist()==[(1,63)]
 early=pd.read_csv(ROOT/'proverka/early_516/validation.csv')
 assert early.loc[early.h.eq(22)&early.branch.eq('full')&early.block.eq('2016'),'delta'].gt(0).all()
 diagnostics=pd.read_csv(ROOT/'proverka/early_516/diagnostics.csv').set_index(['branch','h','k']);row=diagnostics.loc[('T2019',22,63)]
 for value in (row.positive,row.negative,row.oracle):token(value,5)
 f=s.loc[('H516_P63','full',22)];t=s.loc[('H516_P63','T2019',22)];q=g.loc[g.rule.eq('H516_P63')&g.h.eq(22)]
 for axis,count in [('ticker',14),('month',69),('year',6)]:assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
 months=q.loc[q.period.eq('full')&q.axis.eq('month')].set_index('key').dq
 assert months.idxmin()=='2022-01' and months.idxmax()=='2022-04'
 assert f.fixed==157 and f.new==84
 token((f.rmse-f.rmse0)*1e4,3);token((f.mae-f.mae0)*1e4,3)
 token(100*(f['mean']/f.mean0-1),2);token(100*(f.lrv/f.lrv0-1),2);assert f.dm<f.dm0
 token(dm.loc[('full',22,'H516_P63'),'p2'],6);token(dm.loc[('full',22,'H516_P63'),'p2_hln'],6)
 boot=pd.read_csv(ROOT/'g006/checks/d0/SUMMARY_516.csv').set_index(['rule','period','h']);token(boot.loc[('H516_P63','full',22),'p_boot'],4)
 token(score.loc[('full_bez2022',22,'H516_P63'),'m17'],6)
 for period in ('full','extended'):token(score.loc[(period,1,'H516_P63'),'m17'],6)
 assert score.loc[('full',1,'H516_P63'),'m17']>.292 and score.loc[('extended',1,'H516_P63'),'m17']<=.292
 token(score.loc[('T2019',22,'H516_P63'),'m17'],6)
 for axis,count in [('ticker',6),('month',7)]:assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==count
 papers=q.loc[q.period.eq('T2019')&q.axis.eq('ticker')].set_index('key').dq
 assert papers.idxmin()=='PHOR' and papers.idxmax()=='MTLR'
 shock=q.loc[q.period.eq('T2019')&q.axis.eq('shock')];assert len(shock)==4 and shock.dq.gt(0).all()
 token(abs(t.mae-t.mae0)*1e4,4);token((t.rmse-t.rmse0)*1e4,5)
 assert t.fixed==6 and t.new==17 and t.dmae<0 and t.dmse>0 and 'В масштабе 10⁴ при уменьшении MAE' in text
 previous={}
 for n in (513,514,515,516):
  p=pd.read_csv(ROOT/f'krug_{n}/REZ.csv').set_index(['period','h','pravilo'])
  for period in ('full','T2019'):
   values=[p.loc[(period,h,f'H{n}_P63'),'m17'] for h in (1,5,22)];previous[n,period]=values
   line=' '.join(f'{v:.6f}'.replace('.',',') for v in values)
   assert line in text,(n,period,line)
 for n in (513,514,515):
  for period in ('full','T2019'):
   assert previous[516,period][0]<previous[n,period][0]
   assert previous[516,period][1]>previous[n,period][1]
   assert (previous[516,period][2]<previous[n,period][2])==(period=='full')
 print('PASS516 analysis: criterion20, early gain/cost/oracle, full/T2019 groups, metric changes and p values; all24 recorded P63 comparison cells and signs vs513–515; archive inventory and other review claims outside scope')


if __name__=='__main__':audit()
