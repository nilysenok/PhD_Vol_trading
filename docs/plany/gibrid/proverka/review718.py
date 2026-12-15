from run718 import *
from math import log1p
seal('FREEZE718.txt')
t,r,m=(load(D/(a+'718.csv')) for a in ('decisions','rows','masks'))
def years(x):
 if 'kind' in x:x=x[x.kind=='year']
 for y in ('2015','2016'):
  a=x[x.block==y].drop(columns='block').set_index('branch')
  pd.testing.assert_frame_equal(a.loc['full'].reset_index(drop=True),a.loc['T2019'].reset_index(drop=True),check_exact=True)
 return x[x.branch=='T2019']
T=years(t);R=years(r);M=years(m)
for key in ('d','e'):
 print(key)
 for (h,ch),g in T.groupby(['h','channel']):
  g=g.set_index('block');a,b=g.loc['2016',key+'passes'],g.loc['2018',key+'passes']
  print(h,ch,','.join(f'{v:+.9f}' for v in g[key]),list(g[key+'positive']),list(g[key+'negative']),a if a==b else 0)
cols=['pairs','partial','unknown']+['f'+str(i) for i in range(8)]
print(M.groupby('block')[cols].sum().to_string())
print('all',M[cols].sum().to_dict())
print('missing',R.groupby(['block','channel']).width.max())
for ch,part in R.groupby('channel'):
 print(ch,'by year')
 print(part.groupby('block')[[f'x{x}c{c}' for x,c in np.ndindex(3,5)]].sum().to_string())
for (b,h,k),g in R.groupby(['block','h','channel']):
 a=g.set_index('ticker').d
 print(b,h,k,a.idxmin(),a.min(),a.idxmax(),a.max())
print('size',.05-log1p(.05),log1p(.05)-.05/1.05)
print('PASS')
