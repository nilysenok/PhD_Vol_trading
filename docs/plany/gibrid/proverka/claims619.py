from score619 import *
import hashlib
print(hashlib.sha256((P/'deep_619/ANALIZ.md').read_bytes()).hexdigest())
errors=[]
def ck(x,a,n=6):
 print(x,a)
 if abs(round(float(x),n)-a)>=1e-12:errors.append((x,a))
data=load(D/'ledger619.csv')
w=load(D/'params619.csv')
p=load(D/'opened619.csv')
grp=load(D/'groups619.csv')
ga=load(D/'gains619.csv')
dc=load(D/'decision619.csv')
ct=load(D/'counts619.csv')
assert len(dc)==18 and dc.outer.sum()==1 and dc.passed.sum()==0 and dc.wins.sum()==0
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index('signal')
 param=w[(w.block==y)&(w.h==22)].set_index('rule')
 pen=p[(p.block==y)&(p.h==22)]
 print('dates',param.dates.unique(),pen.opened.unique())
 assert (param.dates==[162,490][j]).all()
 assert (pen.opened==[5291,5335][j]).all() and (m.days*22-253==pen.opened.iloc[0]).all()
 for i,r in enumerate(['XP','OR','F','QR','NR','SR','SK','SC']):
  ck(a.loc[r,22],[[.314174,.313879,.313878,.313867,.313874,.313867,.313867,.313884],[.425923,.427188,.427178,.427351,.427265,.427093,.427097,.427185]][j][i])
 dec=dc[(dc.branch==['full','T2019'][j])&(dc.h==22)&(dc.signal=='S')].iloc[0]
 assert dec.names==[8,12][j] and dec.outer==bool(1-j)
 if j:
  ck(a.loc['SR',22]-a.loc['XP',22],.001171)
  ck((a.loc['SR',5]-a.loc['F',5])*1e6,307.611,3)
 for i,h in enumerate([1,5,22]):
  ck((a.loc['OR',h]-a.loc['SR',h])*1e6,[[-.710,18.286,11.700],[.157,-3.980,94.550]][j][i],3)
 for i,r in enumerate(['SR','QR','NR']):
  ck(param.loc[r,'beta'],[[-.021150,.049712,.019258],[-.027568,.053225,.023113]][j][i])
 for i,r in enumerate(['SC','SK']):
  ck((a.loc[r,22]-a.loc['SR',22])*1e6,[[16.987,.097],[91.453,3.639]][j][i],3)
 assert ct[(ct.rule=='SR')&(ct.block==y)&(ct.h==22)].different.sum()==[4250,4284][j]
 d=names.OR-names.SR;u=d.loc['ticker'];mo=d.loc['month']
 assert (u>0).sum()==[8,11][j] and (mo>0).sum()==[5,8][j]
 ck(mo[['2016-10','2018-03'][j]],[.000033,.000060][j])
 ck(mo[['2016-07','2018-11'][j]],[-.000014,-.000004][j])
 assert u.idxmax()=='MTLR';ck(u.max(),[.000016,.000028][j])
 assert (d.loc['t'][['0','1']]>0).all()
 if j:ck(d.loc['t']['0'],.000072)
 else:assert u.max()>u.sum()
 v=gains.loc['S']
 ck(v.best_v,[.000009,.000034][j])
 ck(-v.cost,[.000136,.000082][j]);ck(v.linear,[.000158,.000110][j]);ck(-v.logpart,[.000146,.000016][j])
 assert (v.false_up,v.up)==[(1678,2246),(1605,2254)][j]
 for i,r in enumerate(['rmse','mae']):
  ck(m.loc['SR',r]*1e4,[[4.827819,3.012241],[7.952851,2.652967]][j][i])
  assert m.loc['SR',r]<m.loc['OR',r]
assert not errors,errors
print('PASS')
