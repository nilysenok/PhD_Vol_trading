"""Registered 511 analysis arithmetic only, no new evaluations."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]/'docs/plany/gibrid'


def audit():
 text=(ROOT/'deep_511/ANALIZ.md').read_text();s=pd.read_csv(ROOT/'deep_511/SUMMARY.csv').set_index(['rule','period','h']);g=pd.read_csv(ROOT/'deep_511/GROUPS.csv',dtype={'key':str});score=pd.read_csv(ROOT/'krug_511/REZ.csv').set_index(['period','h','pravilo']);old=pd.read_csv(ROOT/'krug_510/REZ.csv').set_index(['period','h','pravilo'])
 def token(value,precision):assert f'{value:.{precision}f}'.replace('.',',').replace('-','−') in text,(value,precision)
 gain=[]
 for rule in ('P5','P22','P63'):
  name='H511_'+rule
  gain.append(old.loc[('T2019',22,'H510_P22'),'m17']-score.loc[('T2019',22,name),'m17'])
  assert gain[-1]>0
  assert score.loc[('full_bez2022',22,name),'m17']>old.loc[('full_bez2022',22,'H510_P22'),'m17']
  for h,goal in ((1,.292),(5,.469),(22,.678)):assert score.loc[('full',h,name),'m17']<=goal
 token(min(gain),6);token(max(gain),6)
 token(score.loc[('full_bez2022',22,'H511_P5'),'m17']-old.loc[('full_bez2022',22,'H510_P22'),'m17'],9)
 token(score.loc[('T2019',22,'H511_P22'),'m17']-.310,6)
 f=s.loc[('H511_P22','full',22)];t=s.loc[('H511_P22','T2019',22)];q=g.loc[g.rule.eq('H511_P22')&g.h.eq(22)]
 for axis,count in [('ticker',16),('month',76),('year',6)]:assert int(q.loc[q.period.eq('full')&q.axis.eq(axis),'dq'].lt(0).sum())==count
 years=q.loc[q.period.eq('full')&q.axis.eq('year')].set_index('key').dq
 assert years.idxmin()=='2022' and years.idxmax()=='2020'
 assert f.fixed==134 and f.new==66
 token((f.rmse-f.rmse0)*1e4,3);token((f.mae-f.mae0)*1e4,3)
 token(100*(f['mean']/f.mean0-1),2);token(100*(f.lrv/f.lrv0-1),2);assert f.dm<f.dm0
 for axis,count in [('ticker',5),('month',6)]:assert int(q.loc[q.period.eq('T2019')&q.axis.eq(axis),'dq'].lt(0).sum())==count
 for axis,best,worst in [('ticker','PHOR','MTLR'),('month','2019-11','2019-12')]:
  values=q.loc[q.period.eq('T2019')&q.axis.eq(axis)].set_index('key').dq
  assert values.idxmin()==best and values.idxmax()==worst
 shock=q.loc[q.period.eq('T2019')&q.axis.eq('shock')]
 assert len(shock)==4 and shock.dq.gt(0).all()
 assert t.fixed==3 and t.new==16 and t.dmae<0 and t.dmse>0
 print('PASS 511 analysis: registered hypothesis vs H510_P22, goals, groups, counts, error metrics and DM arithmetic; causal explanations not established by this check')


if __name__=='__main__':audit()
