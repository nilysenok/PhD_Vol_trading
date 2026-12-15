from pre697 import *
def sheet(tag):return pd.read_csv(D/(tag+'697.csv'),float_precision='round_trip')
q=sheet('quarter')
x=sheet('summary')
a=sheet('intervals')
p=sheet('personal')
last=x[(x.part=='P')&(((x.branch=='full')&(x.year==2016))|((x.branch=='T2019')&(x.year==2018)))]
assert len(last)==6
assert (last[['S','V','A']]<9).all().all()
assert (last.GD==0).all() and (last[['GS','GV','GA']]==1).all().all()
assert (last.h.value_counts()==2).all()
assert np.max(abs(q.S-q.V))<1e-11
assert (abs(q['shift'])<=q.bound+1e-11).all()
print('LAST',last.to_string(index=False))
print('h22',x[x.h==22].to_string(index=False))
print('ALL',a.query('ticker=="ALL" and part=="P"').to_string(index=False))
print('shift abs',q.loc[q['shift'].abs().idxmax()].to_string())
print('bound max',q.loc[q.bound.idxmax()].to_string())
print(q.groupby('h')[['D','S','V','A']].min().to_string())
for _,r in last.iterrows():
 v=a[(a.part=='P')&(a.branch==r.branch)&(a.year==r.year)&(a.h==r.h)&(a.ticker!='ALL')]
 print(r.branch,r.h)
 for ch in 'DSVA':
  t=v[v[ch+'sign']!=0].set_index('ticker')[ch+'sign']
  print(ch,t.to_dict())
print('PASS')
