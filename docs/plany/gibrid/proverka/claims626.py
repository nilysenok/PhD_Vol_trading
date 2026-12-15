from score626 import *
import hashlib
print(hashlib.sha256((P/'deep_626/ANALIZ.md').read_bytes()).hexdigest())
errors=[]
def ck(x,a,n=6):
 print(x,a)
 if abs(round(float(x),n)-a)>=1e-12:errors.append((x,a))
data=load(D/'ledger626.csv')
w=load(D/'params626.csv')
grp=load(D/'groups626.csv')
ga=load(D/'gains626.csv')
dc=load(D/'decision626.csv')
e=load(D/'energy626.csv')
assert len(dc)==18 and dc.passed.sum()==0
assert data.n.sum()==1162494 and len(data)==918 and (data.days*17).sum()==1309170
assert (e[e['rank']==0].zero==1).all()
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index('signal')
 param=w[(w.block==y)&(w.h==22)].set_index('rule')
 active=e[(e.block==y)&(e['rank']>0)]
 for i,r in enumerate('XP LR JR CR'.split()):
  ck(a.loc[r,22],[[.314174,.314198,.314192,.314126],[.425923,.425915,.425948,.426240]][j][i])
 for k,t in enumerate('LJC'):
  mask=active[active.rule==t+'R']
  assert (mask.zero==0).all()
  for i,h in enumerate([1,5,22]):
   ck((a.loc['XP',h]-a.loc[t+'R',h])*1e6,[[[66,-37,369],[72,-23,79],[-24,-18,48]],[[248,-3,-227],[22,-34,-29],[7,-25,-317]]][j][i][k],0)
   rank=mask[mask.h==h]['rank']
   print(y,h,t,len(rank),rank.value_counts().to_dict())
   assert (rank==4).sum()==1 and (rank==5).sum()==len(rank)-1
  ck(mask[mask.h==22].energy.mean(),[[.7603,.7318,.6468],[.7501,.7535,.6620]][j][k],4)
 assert a.loc['LR',22]>a.loc['LC',22] and a.loc['CR',22]>a.loc['CE',22]
 assert (a.loc['JR']>a.loc['XP']).all()
 assert (np.sign(a.loc['XP']-a.loc['CR'])==1-2*j).all()
 ck(param.loc['LR','beta'],[-.006291,-.001661][j])
 assert param.loc['LR','stable']==(not j) and param.loc['CR','stable']
 d=names.XP-names.CR;u=d.loc['ticker'];mo=d.loc['month']
 assert (u>0).sum()==[10,4][j] and (mo>0).sum()==[6,3][j]
 assert (np.sign(d.loc['t'][['0','1']])==1-2*j).all()
 if j:
  z=dc[(dc.branch=='T2019')&(dc.signal=='L')].set_index('h')
  assert z.loc[1,'outer'] and z.loc[5,'outer']
  assert (z.loc[1,'wins'],z.loc[5,'wins'],z.loc[1,'names'],z.loc[5,'names'])==(0,1,10,9)
  ck(param.loc['LR','total'],-.071771);ck(param.loc['LR','low'],-.174342)
  ck(mo['2018-03'],-.000145);ck(u['MTLR'],-.000131)
  assert gains.loc['C','up']==1943 and gains.loc['C','false_up']==1400
  ck(gains.loc['C','cost'],-.000979)
  ck(gains.loc['L','best_v'],.000010)
  assert gains.loc['L','best_v']>gains.loc['L','gain']
 else:ck(a.loc['LR',1]-a.loc['LK',1],.000005)
 ck(gains.loc['C','linear'],[.000059,-.000288][j]);ck(gains.loc['C','logpart'],[-.000011,-.000029][j])
 for i,r in enumerate(['XP','LR','CR']):
  ck(m.loc[r,'rmse']*1e4,[[4.833426,4.833512,4.832562],[7.951576,7.951570,7.951937]][j][i])
  ck(m.loc[r,'mae']*1e4,[[3.026214,3.026264,3.025994],[2.669094,2.669093,2.669678]][j][i])
assert not errors,errors
print('PASS')
