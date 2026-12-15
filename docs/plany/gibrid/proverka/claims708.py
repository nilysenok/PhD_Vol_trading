from review708 import *
doc=(P/'deep_708/ANALIZ.md').read_bytes()
print(hashlib.sha256(doc).hexdigest())
tab=doc.decode().split('```')[1::2]
vals=v.groupby('year')[['requests','Z','M','N','R']].sum()
assert [list(map(int,t.split())) for t in tab[0].strip().splitlines()[1:]]==vals.reset_index().values.tolist()
q=v.groupby('ticker')[['Z','F_nz','V_nz','edge_loss','sole','requests','M']].sum()
a=tab[1].split()
assert dict(zip(a[::2],map(int,a[1::2])))==q.V_nz.to_dict()
assert (q.Z==1007).all() and (q.F_nz==1007).all() and (q.requests==1008).all() and (v.R==v.L).all() and not v.U.any()
assert q.loc['LSRG','M']==765382
assert q[q.sole>0][['edge_loss','sole']].values.tolist()==[[111,780],[1,1],[0,17]]
assert q.edge_loss.sum()==112 and g.passed.all() and len(g)==24
for channel,ref,expect in [('S','SR',[.488495,.537441]),('V','VR',[.665205,.676989]),('A','S',[.994250,.996753])]:
 x=c[(c.channel==channel)&(c.ref==ref)&(c.h==22)&~c.block.str.contains('Q')]
 print(channel,x.cosine.tolist(),x.remainder.tolist())
 assert [round(f,6) for f in x.cosine]==expect
 if channel=='A':assert [round(100*f,4) for f in x.remainder]==[1.1468,.6484]
rng=np.random.default_rng(42)
for j in range(2):
 x=rng.normal(size=51)
 y=rng.normal(size=(51,51))
 H0=y-y.T if not j else x[:,None]-x[None,:]
 R=H0.sum(1)
 for a in range(51):
  for b in range(51):
   if a==b:continue
   via=fsum(H0[a,k]+H0[k,b] for k in range(51) if k not in (a,b))
   assert abs(via-(R[a]-R[b]-2*H0[a,b]))<1e-12
   if j:assert abs(via/98-H0[a,b]/2)<1e-12
print('PASS')
