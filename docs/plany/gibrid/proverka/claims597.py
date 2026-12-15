"""K600 analytical claims audit from existing independent CSVs."""
from pathlib import Path
import pandas as pd
D=Path(__file__).resolve().parent
def read(k):return pd.read_csv(D/(k+'597.csv'),float_precision='round_trip',dtype={'block':str,'key':str})
t=' '.join((D.parent/'deep_597/ANALIZ.md').read_text().split())
l=read('ledger');g=read('groups');z=read('gains');p=read('params');r=read('decision')
assert len(l)==702 and l.days.sum()*17==1001130 and len(p)==10098 and len(z)==162
assert len(r)==18 and not r.passed.any() and not r.outer.any()
def fmt(v,k=6):return ('%.*f'%(k,v)).replace('.',',').replace('-','−')
issues=[]
def check(s):
 if s not in t:issues.append(s)
def near(v,n,k=6):
 if abs(v-n)>.5*10**(-k):issues.append((v,n,k))
def condition(flag,where):
 if not flag:issues.append(where)
for q in 'XP W L D A V'.split():
 x=l[(l.h==22)&(l.rule==q)].set_index('block')
 check(q+' '+' '.join(fmt(x.loc[y,'loss']) for y in ['2016','2018']))
for i,y in enumerate(['2016','2018']):
 a=p[(p.block==y)&(p.h==22)]
 print(y,'n',a.n.min(),a.n.max())
 condition((a.n.min(),a.n.max())==[(149,165),(390,406)][i],'n')
 x=l[l.block==y].pivot(index='rule',columns='h',values='loss')
 condition((x.loc['W']>x.loc['XP']).tolist()==[True,True,i==0],('W',y))
 condition(x.loc['XP',1]<x.loc['D',1]<x.loc['W',1],('D1',y))
 condition(x.loc['Q',22]>x.loc['K',22],('Q',y))
 if i:condition(x.loc['D',5]>x.loc['T',5],'D5')
 m=l[(l.h==22)&(l.block==y)].set_index('rule')
 condition(m.loc['L','mae']<m.loc['W','mae'] and m.loc['L','rmse']>m.loc['W','rmse'],('error',y))
 print(m[['rmse','mae']].loc[['L','W']]*1e4)
 if i:
  for rule,rr,ma in [('L',7.9974,2.7762),('W',7.9817,2.8239)]:
   near(m.loc[rule,'rmse']*1e4,rr,4);near(m.loc[rule,'mae']*1e4,ma,4)
 u=g[(g.block==y)&(g.h==22)&(g.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 zz=z[(z.h==22)&(z.block==y)].set_index('signal')
 for ch,parent in [('L','W'),('D','W'),('V','A')]:
  f=u[parent]-u[ch];wins=(f['ticker']>0).sum()
  winm=(f['month']>0).sum();wint=(f['t']>0).sum()
  print(y,ch,'wins',wins,winm,wint,'phase',f['t'].to_dict())
  if ch=='L':
   condition(wins==[12,4][i] and wint==[2,0][i],('L',y))
   near(f['ticker']['SBER'],[.000811,-.003214][i])
   near(f['month'].sum(),[.001911,-.009919][i])
   if not i:
    near(f['month']['2016-09'],.003389);near(f['month']['2016-01'],-.003883)
   else:
    near(f['month']['2018-03'],-.009388)
    for k,target in [('linear',-.039900),('logpart',.029982),('cost',-.003330),('up',767),('false_up',564)]:near(zz.loc[ch,k],target)
  if ch=='D':
   near(f['ticker']['AFLT'],[.000252,-.000323][i])
   if i:
    condition(wint==1,'D2018');near(zz.loc[ch,'gain'],-.000009);near(zz.loc[ch,'pos'],.002983)
   else:
    print('monthly D−W savings',f['month'].to_dict())
    condition(wins==16 and winm==11 and len(f['month'])==11 and wint==2,'D2016')
    empty=g[(g.block==y)&(g.h==22)&(g.axis=='month')&(g.n==0)]
    condition(set(empty.key)=={'2016-12'} and len(empty)==13,'Dec2016')
  if ch=='V':condition(wint==0 and (f['t']<0).all(),('V',y))
print('discrepancies',issues)
assert not issues
print('PASS')
