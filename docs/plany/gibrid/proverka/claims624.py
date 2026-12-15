from score624 import *
import hashlib
print(hashlib.sha256((P/'deep_624/ANALIZ.md').read_bytes()).hexdigest())
errors=[]
def ck(x,a,n=6):
 print(x,a)
 if abs(round(float(x),n)-a)>=1e-12:errors.append((x,a))
data=load(D/'ledger624.csv')
w=load(D/'params624.csv')
grp=load(D/'groups624.csv')
ga=load(D/'gains624.csv')
dc=load(D/'decision624.csv')
ma=load(D/'graph624.csv')
assert len(dc)==18 and dc.passed.sum()==0
assert data.n.sum()==1299258 and len(data)==1026 and (data.days*17).sum()==1463190
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index('signal')
 param=ma[(ma.block==y)&(ma.h==22)]
 assert (param.pairs==[294,798][j]).all()
 pp=w[(w.block==y)&(w.h==22)]
 assert pp.active_days.eq([148,476][j]).all()
 ck(pp[pp.rule=='LR'].b7.item(),[.009177,.000653][j])
 for i,r in enumerate('XP A G LR JR CR CC CE CK'.split()):
  ck(a.loc[r,22],[[.314174,.303546,.304776,.304894,.304795,.304850,.305892,.305570,.303613],[.425923,.439471,.440970,.440968,.441006,.440804,.441280,.439531,.439308]][j][i])
 for k,t in enumerate('LJC'):
  for i,h in enumerate([1,5,22]):
   ck((a.loc['G',h]-a.loc[t+'R',h])*1e6,[[[122,-123,112],[154,-75,-407],[-117,-18,-73]],[[328,-13,24],[114,22,10],[2,-35,166]]][j][i][k],0)
   print('R over K loss',y,t,h,a.loc[t+'R',h]-a.loc[t+'K',h])
   assert a.loc[t+'R',h]>a.loc[t+'K',h] and a.loc['G',h]>a.loc['A',h]
   if h<22:assert a.loc['LR',h]<min(a.loc['LC',h],a.loc['G',h])
  q=param[param.signal==t]
  conc=fsum(q.weight**2)/17
  print(t,conc)
  if t!='J':ck(conc,[[.062753,.062944],[.062595,.062683]][j][int(t=='C')])
 assert a.loc['G',22]<a.loc['JR',22]<a.loc['JC',22]
 ck(a.loc['CC',22]-a.loc['CR',22],[.001042,.000476][j])
 d=names.G-names.CR;u=d.loc['ticker'];mo=d.loc['month']
 assert (u>0).sum()==[8,13][j] and (mo>0).sum()==[5,8][j]
 for t in 'LJC':
  row=gains.loc[t]
  print('false up',y,t,row.false_up,row.up,row.false_up/row.up,row.cost)
 if j:
  ck(u['AFLT'],.000062);ck(u['MTLR'],-.000053)
  assert (d.loc['t'][['0','1']]>0).all()
  ck(gains.loc['C','best_v'],.000106);ck(gains.loc['C','gain'],.000166)
  ck(a.loc['CR',22]-a.loc['CE',22],.001273)
  assert gains.loc['G','linear']<0 and gains.loc['G','logpart']<0
  assert gains.loc['C','up']==2075 and gains.loc['C','false_up']==1371
  ck(gains.loc['C','cost'],-.000446)
 else:
  assert a.loc['LE',1]<a.loc['LR',1]
  ck(mo['2016-05'],-.000139);ck(d.loc['t']['1'],-.000084)
  ck(gains.loc['G','linear'],.002610);ck(gains.loc['G','logpart'],-.003840)
 for i,r in enumerate(['A','G','CR']):
  ck(m.loc[r,'rmse']*1e4,[[4.659680,4.673955,4.673639],[7.950293,7.954558,7.954251]][j][i])
  ck(m.loc[r,'mae']*1e4,[[2.664405,2.686747,2.686893],[2.532686,2.540222,2.539816]][j][i])
assert not errors,errors
print('PASS')
