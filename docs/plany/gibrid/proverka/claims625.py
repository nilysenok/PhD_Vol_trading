from score625 import *
import hashlib
print(hashlib.sha256((P/'deep_625/ANALIZ.md').read_bytes()).hexdigest())
errors=[]
def ck(x,a,n=6):
 print(x,a)
 if abs(round(float(x),n)-a)>=1e-12:errors.append((x,a))
data=load(D/'ledger625.csv')
w=load(D/'loads625.csv')
grp=load(D/'groups625.csv')
ga=load(D/'gains625.csv')
dc=load(D/'decision625.csv')
assert len(dc)==18 and dc.passed.sum()==0
assert data.n.sum()==1709550 and len(data)==1350 and (data.days*17).sum()==1925250
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index(['parent','signal'])
 p=w[(w.block==y)&(w.h==22)&(w.signal=='L')]
 med=p['info'].median()
 ck(med,[104.,399.65][j],2)
 ck(22/(22+med),[.175,.052][j],3)
 for i,r in enumerate('XP LI LM LR LO JI JM JR JO CI CM CR CO'.split()):
  ck(a.loc[r,22],[[.314174,.316786,.316757,.316764,.314151,.317360,.317307,.317306,.314179,.319390,.320375,.320455,.318534],[.425923,.427852,.427805,.427805,.425119,.430330,.430321,.430320,.426028,.432941,.433106,.433124,.427106]][j][i])
 for k,t in enumerate('LJC'):
  for i,s in enumerate('IMO'):
   ck((a.loc[t+s,22]-a.loc[t+'R',22])*1e6,[[[21.81,53.73,-1064.96],[-6.47,1.16,-80.49],[-2612.33,-3126.57,-1920.76]],[[46.98,9.69,-182.89],[-.83,.23,-17.78],[-2686.06,-4292.43,-6018.39]]][j][i][k],2)
  for h in H:assert (a.loc[t+'R',h]<a.loc['XP',h])==bool(j and h==1 and t=='L')
 assert a.loc['JD',22]<a.loc['JR',22]
 assert a.loc['LO',22]<a.loc['XP',22] and a.loc['LO',5]>a.loc['XP',5]
 d=names.JI-names.JR;u=d.loc['ticker'];mo=d.loc['month']
 assert (u>0).sum()==[15,11][j] and (mo>0).sum()==[9,4][j]
 assert (d.loc['t'][['0','1']]>0).all()
 if j:
  ck(u['NVTK'],.000010);ck(u['RTKM'],-.000012)
  ck(a.loc['XP',1]-a.loc['LR',1],.002968)
  ck(a.loc['LI',1]-a.loc['LR',1],.000002)
  ck(abs(p.R-p.M).max(),.000042);ck(abs(p.R-p.I).max(),.001028)
  z=gains.loc[('JI','JR')]
  ck(z.best_v,.000013);ck(z.gain,.000010)
  assert z.up==2298 and z.false_up==1643
  ck(z.cost,-.000086)
 d=names.LI-names.LR
 assert (d.loc['month']>0).sum()==7 and (d.loc['ticker']>0).sum()==[8,11][j]
 if not j:assert d.loc['t']['0']<0
 assert ((names.CI-names.CR).loc['t'][['0','1']]<0).all()
 z=gains.loc[('CI','CR')]
 ck(z.linear,[.004415,.000732][j]);ck(z.logpart,[-.005480,-.000915][j])
 for i,r in enumerate(['LI','LR','JI','JR']):
  ck(m.loc[r,'rmse']*1e4,[[4.854751,4.854806,4.866036,4.865513],[7.954084,7.954031,7.957211,7.957175]][j][i])
  ck(m.loc[r,'mae']*1e4,[[3.041643,3.041609,3.053365,3.053025],[2.673150,2.673098,2.674410,2.674434]][j][i])
assert not errors,errors
print('PASS')
