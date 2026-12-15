from score617 import *
import hashlib
print(hashlib.sha256((P/'deep_617/ANALIZ.md').read_bytes()).hexdigest())
errors=[]
def ck(x,a):
 print(x,a)
 if abs(round(float(x),6)-a)>=1e-12:errors.append((x,a))
data=load(D/'ledger617.csv')
w=load(D/'weights617.csv')
p=load(D/'pen617.csv')
grp=load(D/'groups617.csv')
ga=load(D/'gains617.csv')
dc=load(D/'decision617.csv')
assert len(dc)==18 and dc.outer.sum()==0 and dc.passed.sum()==0 and dc.wins.sum()==0
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index('signal')
 param=w[w.block==y].set_index('h')
 pen=p[p.block==y].set_index('h')
 assert tuple(pen.loc[22,['rows','dates','shared','private']])==[(29,16,18,16),(125,81,66,81)][j]
 for i,r in enumerate(['XP','F','CR','LR','DR','Z']):
  ck(a.loc[r,22],[[.314174,.314890,.314858,.314803,.314867,.315000],[.425923,.424034,.424059,.424084,.424049,.423983]][j][i])
 for l in 'CLD':
  assert (a.loc[l+'R',22]-a.loc['F',22])*(2*j-1)>0
  if (l=='L')==bool(j):assert a.loc[l+'R',22]>a.loc[l+'K',22]
  assert (a.loc[l+'R',[1,5]]<a.loc['F',[1,5]]).all()
 ck(param.loc[22,'Fi'],[.513680,.582436][j])
 ck(param.loc[22,'LRi'],[.485589,.551857][j])
 assert param.loc[22,'Fm']<.009
 assert (dc[(dc.branch==['full','T2019'][j])&(dc.h==5)].names==[15,0][j]).all()
 if j:
  ck(pen.loc[5,'Cm'],.997959);ck(pen.loc[5,'Ci'],.006578)
  ck(a.loc['F',5],.443776);ck(a.loc['CR',5],.439317);ck(a.loc['XP',5],.416263)
 d=names.XP-names.DR;u=d.loc['ticker'];mo=d.loc['month']
 assert (u>0).sum()==[10,12][j] and (mo>0).sum()==[7,8][j]
 for col,pair in [('rmse',[4.821825,7.943902]),('mae',[2.990080,2.629941])]:
  ck(m.loc['DR',col]*1e4,pair[j])
  assert m.loc['DR',col]<m.loc['XP',col]
 v=gains.loc['D']
 ck(v.cost,[-.006037,-.005345][j]);ck(v.linear,[-.000061,.001992][j]);ck(v.logpart,[-.000632,-.000119][j])
 assert (v.false_up,v.up)==[(1604,2165),(1340,1971)][j]
 ck(v.best_v,[.000119,.000538][j])
 if j:ck(v.gain,.001873);assert v.best_v<v.gain
 assert (mo.idxmax(),mo.idxmin())==[('2016-11','2016-08'),('2018-10','2018-03')][j]
 ck(mo.max(),[.000448,.000653][j]);ck(mo.min(),[-.000826,-.001174][j])
 assert u.idxmin()=='MTLR'
 ck(u[['LSRG','SBER'][j]],[.000590,.001285][j]);ck(u.min(),[-.000985,-.001413][j])
 ck(d.loc['t']['1'],[.000498,.002065][j]);ck(d.loc['t']['0'],[-.001191,-.000192][j])
assert not errors,errors
print('PASS')
