from pathlib import Path
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
def get(tag):return pd.read_csv(D/(tag+'691.csv'),dtype={'block':str,'segment':str},float_precision='round_trip')
e=get('energy');p=get('pairs')
q=p[p.ticker=='all']
assert ((q.pos+q.neg<=1+1e-12)&(q.peak.between(0,1))).all()
for branch,y,minq in [('full','2016',3),('T2019','2018',9)]:
 for ch,sgn in [('S',1),('V',1),('A',1),('V',-1)]:
  c=p[(p.branch==branch)&(p.channel==ch)&(p.segment=='all')]
  a=c[c.ticker=='all']
  outer=a[a.block==y].iloc[0]
  win=int((sgn*a.loc[a.block!=y,'cos']>0).sum())
  names=int((sgn*c.loc[(c.block==y)&(c.ticker!='all'),'cos']>0).sum())
  test=outer.lo if sgn==1 else -outer.hi
  print(branch,ch,sgn,'wins',win,'names',names,'minimum',test,'pass',win>=minq and names>=9 and test>0)
print(e[~e.block.str.contains('Q')].to_string(index=False))
print(q[~q.block.str.contains('Q')].to_string(index=False))
print(q[q.segment=='all'].pivot(index=['branch','block'],columns='channel',values='cos'))
for table in [e,p]:
 for _,t in table.groupby(['block','segment']+(['channel','ticker'] if 'channel' in table else [])):
  if len(t)==2:np.testing.assert_equal(t.iloc[0,3:].values,t.iloc[1,3:].values)
 for i in [table.query('branch=="full" and segment=="2015"'),table.query('branch=="T2019" and segment=="2015"')]:
  a=table.query('branch=="full" and block=="2016" and segment=="all"')
  np.testing.assert_equal(a.iloc[:,3:].values,i.iloc[:,3:].values)
print('PASS')
