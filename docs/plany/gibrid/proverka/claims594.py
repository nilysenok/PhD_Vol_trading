from score594 import *
p=load(D/'wide594.csv')
m=load(D/'moments594.csv')
l=load(D/'ledger594.csv');g=load(D/'groups594.csv');d=load(D/'decision594.csv')
text=' '.join((P/'deep_594/ANALIZ.md').read_text().split())
def fmt(v):return ('%.6f'%v).replace('.',',')
def near(v,x,n=6):assert abs(v-x)<=.5*10**(-n),(v,x,n)
assert len(d)==18 and not d.passed.any() and set(p.loc[p.usedC==0,'ticker'])=={'LSRG','PHOR'}
assert len(l)==648 and l.days.sum()*17==924120
assert not l[(l.h==22)&l.block.isin(['2016','2018'])].zeros.any()
for label in ('B',)+RULES:
 q=l[(l.rule==label)&(l.h==22)].set_index('block').loss
 assert label+' '+fmt(q['2016'])+' '+fmt(q['2018']) in text
for j,y in enumerate(('2016','2018')):
 a=p[p.block==y]
 for col in ['qXP','qA','vXP','vC','qC','alphaG','qIA']:
  print(y,col,a[col].mean())
 for col,val,k in [('qXP',[.005947,.003067],6),('qA',[.007177,.003287],6),('vXP',[.287,.251],3),('vC',[.437,.400],3),('alphaG',[3.10,3.85],2)]:
  near(a[col].mean(),val[j],k)
 if j:near(a.qC.mean(),.001191)
 ratio=m[(m.block==y)&(m.grid==1)].groupby('k').ratio.agg(['mean','count'])
 print('ratios',ratio)
 for k,v in [(1,[.322,.295]),(44,[.269,.286])]:near(ratio.loc[k,'mean'],v[j],3)
 t=l[l.block==y].pivot(index='rule',columns='h',values='loss')
 assert (t.loc['A']>t.loc['XP']).all()
 assert (t.loc['G']>t.loc['XP']).eq(bool(j)).all()
 assert t.loc['AQ',22]<t.loc['A',22]
 if j:assert t.loc['XP',22]<t.loc['GN',22]<t.loc['G',22]
 for label in ('XP','A','G','C'):
  r=l[(l.block==y)&(l.rule==label)&(l.h==22)].iloc[0]
  assert ' '.join((y,label,fmt(1e4*r.rmse),fmt(1e4*r.mae))) in text
 u=g[(g.block==y)&(g.h==22)&(g.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 for label,names,nmonths,phases in [('A',[9,1],[5,1],[1,0]),('G',[13,3],[8,5],[2,0]),('C',[0,11],[3,3],[0,1])]:
  f=u[label]-u.XP
  print(y,label,'wins names/months/t',*(sum(f[k]<0) for k in ['ticker','month','t']),f['t'].to_dict())
  for k,num in [('ticker',names),('month',nmonths),('t',phases)]:
   assert sum(f[k]<0)==num[j]
   near(f[k].sum(),t.loc[label,22]-t.loc['XP',22],11)
  if j and label=='C':
   near(f['month']['2018-03'],-.015263);near(f['month'].sum(),-.007262);print('C annual difference unrounded',f['month'].sum())
   near(f['ticker']['MTLR'],-.005064)
   assert f['t']['1']>0 and f['month'].sum()-f['month']['2018-03']>0
  if j and label=='G':
   near(f['month']['2018-03'],.015684)
   assert f['month'].sum()<f['month']['2018-03']
branch=d[(d.branch=='T2019')&(d.signal=='C')].sort_values('h')
assert branch.outer.all() and list(branch.wins)==[1,1,4]
assert (d[(d.branch=='full')&(d.h==22)&d.signal.isin(['A','G'])].wins==0).all()
assert '0,007262' in text and '0,007263' not in text
for year in ('2016','2018'):
 a=p[p.block==year]
 for rule in RULES:
  q=a['q'+rule];v=a['v'+rule]
  assert int((q==0).sum())==(17 if (rule=='CU' and year=='2018') else 0)
  assert (v>0).all()
 print('alpha range',year,a.alphaG.min(),a.alphaG.max())
print('PASS')
