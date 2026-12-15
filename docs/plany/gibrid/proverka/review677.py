from score677 import *
def archive(tag):return load(D/(tag+'677.csv'))
def ext(tag):
 t=archive(tag)
 return t[~t.block.str.contains('Q')]
f=archive('freeze').pivot(index=['branch','block','h'],columns='rule',values='sha256')
assert len(f)==54
print('capped',archive('params').capped.sum())
print('missing',archive('graph').query('ready==0').groupby(['branch','block']).size())
t=archive('ledger')
g=t.pivot(index=['branch','block','h'],columns='rule',values='loss')
for s in 'SVA':
 v=g[s+'R']
 alt=RULES[:5]+[s+k for k in 'LEGUC']
 d=g[alt].min(1)-v
 print(s,'wins',d[d>1.e-10])
print(archive('decision').to_string(index=False))
g=g[~g.index.get_level_values(1).str.contains('Q')]
for s in 'SVA':
 for p in ['XP']+[s+k for k in 'LEGUC']:
  print(s,p,(g[p]-g[s+'R']).values*1e6)
 h=ext('gains')
 for z in h[(h.signal==s+'R')&(h.parent=='XP')&(h.h==22)].itertuples():
  print(s,z.block,z.up,z.false_up,z.cost*1e6,z.best_v*1e6,z.linear*1e6,z.logpart*1e6)
 for y,t in ext('groups').query('h==22').groupby('block'):
  mat=t.pivot(index=['axis','key'],columns='rule',values='dq')
  d=(mat.XP-mat[s+'R'])*1e6
  names=d.loc['ticker'];months=d.loc['month']
  print(y,s,'names',sum(names>0),names.idxmin(),names.min(),names.idxmax(),names.max(),'months',sum(months>0),months.idxmax(),months.max(),months.idxmin(),months.min(),'t',d.loc['t'].to_dict())
print('AR vs SR',1e6*(g.SR-g.AR))
L=ext('ledger')
print(L[(L.h==22)&L.rule.isin(['XP','SR','VR','AR'])][['rmse','mae']]*1.e4)
print((ext('decomposition').query('h==22').set_index(['block','signal'])[['level','sorting','cost','within_date','gain']]*1e6).to_string())
print('PASS')
prev=load(D/'ledger676.csv').pivot(index=['branch','block','h'],columns='rule',values='loss')
now=archive('ledger').pivot(index=['branch','block','h'],columns='rule',values='loss')
assert prev.index.equals(now.index)
u=pd.DataFrame({'SU-VR':prev.SU-now.VR,'VU-AR':prev.VU-now.AR})*1e6
print(u[~u.index.get_level_values(1).str.contains('Q')].sort_index(level='block').to_string())
print((u>0).groupby(['branch','h']).sum())
