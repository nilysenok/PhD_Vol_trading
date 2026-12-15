from score659 import *
import hashlib
print(hashlib.sha256((P/'deep_659/ANALIZ.md').read_bytes()).hexdigest())
def ext(tag):
 frame=load(D/(tag+'659.csv'))
 return frame[~frame.block.str.contains('Q')]
L=ext('ledger');g=L.pivot(index=['block','h'],columns='rule',values='loss')
m=ext('moments')
for (y,s),a in m.groupby(['block','signal']):
 print(y,s,'lambdaR',a.lamR.mean(),'inner',a.lamR.between(1.e-12,1-1.e-12,inclusive='neither').sum(),'N',a.N.mean(),'t',a.t.mean())
for s in BASE:
 for p in ['XP','F0',s+'L',s+'K',s+'U',s+'E']:
  print(s,p,(g[p]-g[s+'R']).values*1e6)
 h=ext('gains')
 for z in h[(h.signal==s+'R')&(h.parent=='XP')&(h.h==22)].itertuples():
  print(s,z.block,z.up,z.false_up,z.cost*1e6,z.best_v*1e6,z.linear*1e6,z.logpart*1e6)
 for y,t in ext('groups').query('h==22').groupby('block'):
  mat=t.pivot(index=['axis','key'],columns='rule',values='dq')
  d=(mat.XP-mat[s+'R'])*1e6
  names=d.loc['ticker'];months=d.loc['month']
  print(y,s,'names',sum(names>0),names.idxmin(),names.idxmax(),'months',sum(months>0),months.idxmax(),months.max(),months.idxmin(),months.min(),'t',d.loc['t'].to_dict())
print(L[(L.h==22)&L.rule.isin(['XP','SR','VR','AR'])][['rmse','mae']]*1.e4)
print((ext('decomposition').query('h==22').set_index(['block','signal'])[['level','sorting','cost','within_date','gain']]*1e6).to_string())
print((g.XP-g.SE)*1e6)
print(load(D/'decision659.csv').to_string(index=False))
print('PASS')
