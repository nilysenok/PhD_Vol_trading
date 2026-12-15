from pre687 import *
def sheet(tag):return pd.read_csv(D/(tag+'687.csv'),dtype={'block':str},float_precision='round_trip')
for tag in ('support','geometry','gradient'):
 t=sheet(tag)
 q=t[t.block.str.contains('Q')]
 u=q[q.branch=='full'].drop(columns='branch').reset_index(drop=True)
 z=q[(q.branch!='full')&q.block.isin(u.block)].drop(columns='branch').reset_index(drop=True)
 pd.testing.assert_frame_equal(u,z,check_exact=True)
 print(tag,'all',len(t),'repeats',len(u))
 if tag=='support':
  print(t.to_string(index=False))
  print(t[['issued','h1','h5','h22','complete','mixed']].sum())
  print(t.assign(lost=t.issued-t.complete).groupby('branch').lost.agg(['min','max']))
 if tag=='geometry':
  print(q.groupby(['branch','channel']).peak.agg(['min','max']))
  print(q.groupby(['branch','channel']).cosK.agg(['min','max']))
  a=t[~t.block.str.contains('Q')]
  print(a.to_string(index=False,float_format='%.9f'))
  assert t[t.channel!='K'].cosK.max()<1-1.e-9
  print(t.groupby('channel')[['w0','wx','wz','wu']].max())
print('PASS')
