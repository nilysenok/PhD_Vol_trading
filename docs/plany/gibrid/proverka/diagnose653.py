from score653 import *
w=load(D/'freeze653.csv').pivot(index=['branch','block','h'],columns='rule',values='sha256')
assert (w[['SE','VE','AE']].nunique(axis=1)==1).all()
z=load(D/'params653.csv.gz')
for r in 'EGU':
 t=z[z.rule.str[-1]==r]
 for a in ['center','scale','theta']:
  assert (t[a+'3']==0).all()
  if r=='E':assert (t[a+'2']==0).all()
v=load(D/'opened653.csv');ready=v[v.j.notna()]
for key,t in v.groupby(['branch','block']):
 ids=pd.Series(np.arange(len(t)),index=t.s)
 t=t[t.j.notna()]
 print(key,'session ages',pd.Series(ids[t.s].values-ids[t.j].values).value_counts().to_dict())
assert (ready.latest<ready.s).all() and (ready.j<ready.latest).all()
g=load(D/'graph653.csv.gz');print('varied v',sum(g.groupby(['branch','block','s']).v.nunique()>1))
print('PASS')
