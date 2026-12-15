from score595 import *
p=load(D/'params595.csv')
c=load(D/'counts595.csv')
l=load(D/'ledger595.csv');g=load(D/'groups595.csv');d=load(D/'decision595.csv')
text=' '.join((P/'deep_595/ANALIZ.md').read_text().split())
def fmt(v):return ('%.6f'%v).replace('.',',')
def near(v,x,n=6):assert abs(v-x)<=.5*10**(-n),(v,x,n)
assert len(d)==18 and not d.passed.any() and p.floor.sum()==130
assert len(l)==594 and l.days.sum()*17==847110
passed=d[d.outer]
assert list(passed.signal)==['R','R'] and (passed.branch=='full').all() and (passed.wins==0).all() and list(passed.h)==[5,22]
for label in ('B',)+RULES:
 q=l[(l.rule==label)&(l.h==22)].set_index('block').loss
 assert label+' '+fmt(q['2016'])+' '+fmt(q['2018']) in text
for j,y in enumerate(('2016','2018')):
 a=p[p.block==y]
 assert len(a)==255 and (a.ready==1).all()
 u=a[(a.signal=='R')&(a.group!='F')]
 for b in (a,u):
  print(y,len(b),b.share.max(),b.r.min(),b.r.max(),b.adjusted.min(),b.adjusted.max())
 near(u.share.max(),[.9681,.8961][j],4)
 k=c[(c.block==y)&(c.rule!='XP')&(c.h==22)].groupby('rule')
 assert (k.updates.sum()==[4284,4318][j]).all()
 assert (k.changed.sum()==[4267,4301][j]).all()
 t=l[l.block==y].pivot(index='rule',columns='h',values='loss')
 assert t.loc['R',22]<t.loc['RD',22] and t.loc['T',22]>t.loc['TD',22] and t.loc['E',22]>t.loc['ED',22]
 assert (t.loc[['T','R','E'],1]>t.loc['XP',1]).all()
 if j:assert t.loc['R',22]>max(t.loc['RF',22],t.loc['XP',22])
 for label in ('XP','E','R','T'):
  r=l[(l.block==y)&(l.rule==label)&(l.h==22)].iloc[0]
  assert ' '.join((y,label,fmt(1e4*r.rmse),fmt(1e4*r.mae))) in text
 u=g[(g.block==y)&(g.h==22)&(g.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 for label,names,nmonths,phases in [('E',[11,8],[7,7],[2,0]),('R',[12,3],[9,6],[2,1]),('T',[10,5],[7,7],[1,0])]:
  f=u[label]-u.XP
  print(y,label,'wins names/months/t',*(sum(f[k]<0) for k in ['ticker','month','t']),f['t'].to_dict())
  for k,num in [('ticker',names),('month',nmonths),('t',phases)]:
   assert sum(f[k]<0)==num[j]
   near(f[k].sum(),t.loc[label,22]-t.loc['XP',22],11)
  if not j and label=='T':assert f['t']['0']>0
  if not j and label=='R':
   near(f['month']['2016-07'],-.003325);near(f['month']['2016-10'],.002807)
   near(f['ticker']['SBER'],-.001288);near(f['ticker']['PHOR'],.001267)
  if j:
   near(f['month']['2018-03'],dict(E=.011145,R=.010781,T=.015986)[label])
   if label=='E':near(f['ticker']['AFLT'],.005393)
   else:assert f['month']['2018-03']>f['month'].sum()
   if label=='R':near(f['t']['1'],-.000307);near(f['t']['0'],.008026)
print('PASS')
