from score658 import *
import hashlib
print(hashlib.sha256((P/'deep_658/ANALIZ.md').read_bytes()).hexdigest())
def ext(tag):
 frame=load(D/(tag+'658.csv'))
 return frame[~frame.block.str.contains('Q')]
L=ext('ledger');g=L.pivot(index=['block','h'],columns='rule',values='loss')
f=ext('params')
for tag in ['abs_e','abs_c','rmsSR','rmsVR','rmsAR','cosSK','cosAK']:print(tag,f[tag].values)
np.testing.assert_array_equal(f.t,load(D/'params657.csv').query("block=='2016' or block=='2018'").t)
m=ext('contribution').query('h==22').groupby(['signal','block'])[['k','d','cost','gain','e','costE','gainE']].sum()
print('components\n',(m*1.e6).to_string())
print('sort\n',(ext('decomposition').query("h==22").set_index(['signal','block']).within_date*1e6).to_string())
for s in BASE:
 for p in ['XP',s+'L',s+'K']:
  print(s,p,(g[p]-g[s+'R']).values*1e6)
 h=ext('gains')
 for z in h[(h.signal==s+'R')&(h.parent=='XP')&(h.h==22)].itertuples():
  print(s,z.block,z.up,z.false_up,z.cost*1e6,z.best_v*1e6,z.linear*1e6,z.logpart*1e6)
 for y,t in ext('groups').query('h==22').groupby('block'):
  mat=t.pivot(index=['axis','key'],columns='rule',values='dq')
  d=(mat.XP-mat[s+'R'])*1e6
  names=d.loc['ticker'];months=d.loc['month']
  print(y,s,'names',sum(names>0),names.idxmin(),names['SBER'],'months',sum(months>0),months.idxmax(),months.max(),months.idxmin(),months.min(),'t',d.loc['t'].to_dict())
print(L[(L.h==22)&L.rule.isin(['XP','VR'])][['rmse','mae']]*1.e4)
print('target',len(load(D/'target658.csv')),load(D/'target658.csv').n.min())
print('PASS')
