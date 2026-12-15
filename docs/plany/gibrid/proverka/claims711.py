import pandas as pd,hashlib
from pathlib import Path
print(hashlib.sha256(Path('../deep_711/ANALIZ.md').read_bytes()).hexdigest())
def read(name):return pd.read_csv(name+'711.csv',dtype={'block':str},float_precision='round_trip')
a=read('annual');r=read('rows');s=read('support');g=read('gate')
a=a[a.branch=='T2019']
assert list(a[a.year==2015][['requests','partial','S2','V2','A2']].sum())==[4250,544,60,421,296]
assert not a[a.year>=2016].partial.any()
assert g.groupby('mode').passed.sum().to_dict()=={'bounds':18,'complete':17}
assert not s[s.block=='2015Q1'].pairs.any()
for k,y in enumerate(('2016','2018')):
 for j,ch in enumerate('SVA'):
  b=r[(r.block==y)&(r.h==22)&(r.channel==ch)]
  q=s[(s.block==y)&(s.h==22)&(s.channel==ch)]
  assert list(b[['pairs','partial','resolved','z2']].sum())==[(3866,12434)[k],352,(325,107,235)[j],(27,245,117)[j]]
  assert list(q.groupby('mode').pairs.sum())==[[(3779,3381,3502),(12347,11949,12070)][k][j],(3322,11890)[k]]
  p=[(b.sign==n).sum() for n in (1,-1,0)]
  assert p==([17,0,0] if j<2 else ([14,0,3],[8,4,5])[k])
 v=r[(r.block==y)&(r.h==5)&(r.channel=='V')]
 assert [v.partial.sum(),v.resolved.sum()]==[448,107]
 u=s[s.block==y]
 assert list(u[(u.h==5)&(u.channel=='V')].groupby('mode').pairs.sum())==[(3611,12179)[k]]*2
 assert list(u[(u.h==1)&(u.channel=='S')].groupby('mode').pairs.sum())==[[4094,3679],[12662,12247]][k]
 z=r[(r.block==y)&(r.h==1)&(r.channel=='A')].sign
 assert [(z==n).sum() for n in (1,-1,0)]==[[0,16,1],[17,0,0]][k]
q=s[(s.block=='2015Q2')&(s.channel=='S')&(s.h==22)]
for mode,exp,wins in [('bounds',[37,37,3],[3,11]),('complete',[27,27,1],[2,10])]:
 assert q[q['mode']==mode][['origins','pooled','z1']].drop_duplicates().values.tolist()==[exp]
 assert list(g[(g['mode']==mode)&(g.h==22)&(g.channel=='S')].sort_values('n').wins)==wins
b=r[(r.block=='2018')&(r.h==22)&(r.channel=='S')].set_index('ticker').lower
print(b.idxmin(),b.min(),b.idxmax(),b.max())
assert (b.idxmin(),round(b.min(),6),b.idxmax(),round(b.max(),6))==('PHOR',.093139,'OGKB',.159207)
print('PASS')
