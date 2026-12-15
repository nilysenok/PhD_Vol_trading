from score641 import *
prev=load(D/'freeze640.csv').set_index(rows)
cur=load(D/'freeze641.csv').set_index(rows)
n=0
for key,r in cur.iterrows():
 if key[-1].endswith('G'):
  assert r.sha256==prev.loc[key[:-1]+(key[-1][0]+'R',)].sha256
  n+=1
assert n==162
print('162 G to R exact SHA')
for label in ['members','features','cells','opened','support']:
 assert (D/(label+'640.csv')).read_bytes()==(D/(label+'641.csv')).read_bytes()
 print(label,'PASS')
p=load(D/'params640.csv').set_index(rows)
t=load(D/'params641.csv').set_index(rows)
for key,r in t.iterrows():
 ref=p.loc[key[:-1]+(key[-1][0]+'R',)]
 for v in ['N','mass','gamma','rms','scale','theta','bound','kkt','identified','small','last']:
  assert ref[v]==r[v] or (pd.isna(ref[v]) and pd.isna(r[v]))
 if key[-1][1]=='G':
  for v in ['clipped','reduced','imbalance']:assert ref[v]==r[v]
print('all parent parameters and dates PASS')
