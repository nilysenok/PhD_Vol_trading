from score623 import *
import hashlib
print(hashlib.sha256((P/'deep_623/ANALIZ.md').read_bytes()).hexdigest())
errors=[]
def ck(x,a,n=6):
 print(x,a)
 if abs(round(float(x),n)-a)>=1e-12:errors.append((x,a))
data=load(D/'ledger623.csv')
w=load(D/'personal623.csv')
grp=load(D/'groups623.csv')
ga=load(D/'gains623.csv')
dc=load(D/'decision623.csv')
env=load(D/'envelope623.csv')
ma=load(D/'matrices623.csv')
assert len(dc)==18 and dc.passed.sum()==0
assert data.n.sum()==1436022 and len(data)==1134 and (data.days*17).sum()==1617210
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index('signal')
 param=ma[(ma.block==y)&(ma.h==22)]
 e=env[env.block==y].set_index('h')
 assert e.m[22]==[97,284][j] and e.m[1]==[145,430][j] and e.outside.eq(1).all()
 for i,r in enumerate('F U TR TK JR JK JC ER EK'.split()):
  ck(a.loc[r,22],[[.304150,.304352,.304738,.304482,.304086,.304080,.303916,.304354,.304355],[.436857,.437232,.437870,.437085,.437080,.437073,.436804,.437242,.437243]][j][i])
 for k,t in enumerate('TJE'):
  for i,h in enumerate([1,5,22]):
   ck((a.loc['U',h]-a.loc[t+'R',h])*1e6,[[[30,-52,1],[-572,-162,0],[-386,266,-2]],[[-108,-63,2],[1583,63,-7],[-638,151,-10]]][j][i][k],0)
 for i,r in enumerate(['U','TR','JR','JK']):
  ck(np.linalg.norm(param[param.rule==r][['V','D','R']].to_numpy(),'fro'),[[.399680,.639939,.235094,.241568],[.269692,.694485,.182133,.181790]][j][i])
 assert a.loc['TR',22]>a.loc['TK',22] and (a.loc['TR',5]<a.loc['TK',5])==bool(j)
 d=names.U-names.TR
 assert (d.loc['ticker']>0).sum()==7 and (d.loc['t'][['0','1']]<0).all()
 d=names.U-names.JR;u=d.loc['ticker'];mo=d.loc['month']
 assert (u>0).sum()==[11,10][j] and (mo>0).sum()==[8,4][j]
 if j:
  ck(d.loc['t']['0'],.000255);ck(d.loc['t']['1'],-.000104);ck(u['MTLR'],.000142);ck(gains.loc['J','best_v'],.000288)
 else:
  assert (d.loc['t'][['0','1']]>0).all()
  ck(u['OGKB'],.000197)
 ck(gains.loc['J','logpart'],0.)
 ck(a.loc['JR',22]-a.loc['JK',22],[.000006,.000008][j])
 assert a.loc['JC',22]<a.loc['JR',22]
 assert (gains.loc['E','up'],gains.loc['E','false_up'])==[(9,9),(8,7)][j]
 for i,r in enumerate(['U','TR','JR','ER']):
  ck(m.loc[r,'rmse']*1e4,[[4.653490,4.655603,4.651534,4.653469],[7.951282,7.951607,7.950922,7.951287]][j][i])
  ck(m.loc[r,'mae']*1e4,[[2.645698,2.646613,2.644461,2.645781],[2.565712,2.566903,2.566564,2.565791]][j][i])
assert not errors,errors
print('PASS')
