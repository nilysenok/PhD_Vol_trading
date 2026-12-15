from base625 import *
k=['branch','block','h','signal']
for loads,edges in [(D/'loads625.csv',D/'graph624.csv'),(A/'loads.csv',P/'early_624/graph.csv')]:
 graph_table=load(edges).set_index(k).sort_index()
 count=0;worst=0.
 for tag,t in load(loads).groupby(k):
  e=graph_table.loc[tag].pivot(index='ticker',columns='donor',values='weight')
  assert list(e.index)==list(e.columns)==list(NAMES)
  t=t.set_index('ticker').loc[list(NAMES)]
  for i,name in enumerate(NAMES):
   v=t.loc[name];js=[d for d in NAMES if d!=name]
   a=e.loc[name,js];b=e.loc[js,name]
   assert e.loc[name,name]==0 and abs(fsum(a)-1)<=1e-14 and min(a)>0
   cyc=js[1:]+js[:1]
   assert sorted(a)==sorted([e.loc[name,donor] for donor in cyc])
   p=dict(I=0,R=fsum(a*t.I.loc[js]),M=fsum(t.I.loc[js])/16,
          C=fsum(a.to_numpy()*t.I.loc[cyc].to_numpy()),D=fsum(b*t.I.loc[js])/fsum(b))
   err=[abs((22+v['info'])*v[r]-v.score-22*p[r]) for r in p]
   err.append(abs(v.O*(22+fsum(t['info']))-fsum(t.score)))
   worst=max(worst,max(err));count+=len(err)
 assert count==16524 and worst<1.e-10
 print(loads.name,count,worst,'PASS')
