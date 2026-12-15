from run708 import *
def local(tag):return pd.read_csv(D/(tag+'708.csv'),dtype={'block':str},float_precision='round_trip')
a=local('annual');c=local('contrast');b=local('support');g=local('gate')
v=a[a.branch=='T2019'].copy()
v['available']=v.requests*1275
v['edge_loss']=v.M-v.N
v['sole']=v.N-v.R
v['zero_path']=v.R-v.L
v['blank']=v.requests-v.Z
cols='requests length recorded available M N R L U T Z edge_loss sole zero_path blank'.split()
for key in ('year','ticker'):
 q=v.groupby(key)[cols].sum()
 q['LM']=q.L/q.M;q['Lall']=q.L/q.available
 print(q.to_string())
print(v[cols].sum())
print(c[(c.channel=='A')&(c.ref=='S')&(~c.block.str.contains('Q'))].to_string(index=False))
print(c.groupby(['channel','ref'])[['names','cosine','remainder']].agg(['min','max']).to_string())
print(b[~b.block.str.contains('Q')].groupby(['block','h'])[['pairs','pooled','usable']].min())
print('PASS')
