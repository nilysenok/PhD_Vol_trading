from pre731 import *
labels=['S','R','O','SF','RF','OF','I','B0','N']
parents={k:['XP',k+'G',k+'P',k+'F','I','B0','N'] for k in CH}
def verdict(ch,table,names,br,h):
 controls=RULES[:5]+parents[ch][1:]
 success=np.array([table[rule]-table[FAM[ch]]>1.e-10 for rule in controls]).all(0)
 wins=int(success[:-1].sum())
 return dict(wins=wins,outer=bool(success[-1]),names=names,passed=bool(success[-1] and names>=9 and 4*wins>=3*(len(success)-1)))
def estimate(mem,enabled):
 par=np.zeros((9,17,5))
 if not mem:
  assert not any(enabled)
  return par
 s,i,v,r,x=map(np.concatenate,zip(*mem))
 days,ix,cnt=np.unique(s,return_counts=True,return_inverse=True)
 w=1/cnt[ix]
 for k,use in enumerate(enabled):
  if not use:continue
  assert len(days)>=22 and np.bincount(i,minlength=17).min()>0
  z=x[:,k]
  G=root(z,r,w)
  for t in range(17):
   sel=i==t;u=z[sel]
   P=root(u,r[sel],np.ones_like(u))
   I=fsum(u*u);weight=I/(22+I)
   theta=G+weight*(P-G)
   assert abs(theta)<=.5
   par[k,t]=G,P,I,weight,theta
 return par
def issue(X,F,par):
 effect=[]
 for i in range(3):
  for j in [4,0,1]:effect.append(X[:,:,i]*par[i,:,j])
  effect.append(X[:,:,i+3]*par[i+3,:,4])
 for i in range(6,9):effect.append(X[:,:,i]*par[i,:,4])
 b=np.stack(effect,axis=-1)
 assert abs(b).max()<=.5
 return F[:,:,None]/(1+b)
def generate(save=False):
 frozen('PREFREEZE731.txt');frozen('SYNTH731.txt')
 assert (D/'AUDIT731_0.txt').read_text().endswith('PASS\n')
 ref=load(D/'support731.csv').set_index(['branch','block','h','signal'])
 caps=[];signatures=[];params=[]
 for meta,days,parent,axes,raw,ok,e,X in model():
  br,blk=meta.values()
  if blk=='2015Q1':memory={h:[] for h in H}
  matrices={}
  for k,h in enumerate(H):
   f=parent[h][:,:,1]
   a=[ref.loc[br,blk,h,ch] for ch in CH]
   enabled=[bool(row.warm) for row in a]*2+[bool(a[0].active)]*3
   assert not any(row.warm and row.current_min<1 for row in a)
   assert all(row.active or row.training_days<22 for row in a)
   if memory[h]:assert max(np.max(rec[2]) for rec in memory[h])<days[0]
   par=estimate(memory[h],enabled)
   price=issue(X[h],f,par)
   for ix in [0,-1]:np.testing.assert_equal(issue(X[h][[ix]],f[[ix]],par),price[[ix]])
   for ix,rule in enumerate(labels):
    for i,ticker in enumerate(NAMES):
     params.append(dict(**meta,h=h,rule=rule,ticker=ticker,**dict(zip(('G','P','I','weight','theta'),par[ix,i]))))
   g=np.concatenate((parent[h],price),axis=2)
   assert g.shape==(len(days),17,20) and np.isfinite(g).all() and (g>0).all()
   matrices[h]=g
   for j,rule in enumerate(RULES):
    mat=g[:,:,j]
    if j>=5:
     np.testing.assert_equal(mat[~ok],f[~ok])
     if not any(enabled):np.testing.assert_equal(mat,f)
     for i,ticker in enumerate(NAMES):
      caps.append(dict(**meta,h=h,rule=rule,ticker=ticker,observed=len(days),different=int((abs(mat[:,i]-f[:,i])>1.e-14+1.e-10*f[:,i]).sum())))
    signatures.append(dict(**meta,h=h,rule=rule,days=len(days),sha256=sha(mat)))
   if 'Q' in blk:
    y,v,use=target(axes,days,ok,h)
    j,i=np.nonzero(use)
    assert (days[j]<v[use]).all()
    memory[h].append((days[j],i,v[use],y[use]/f[use],X[h][use]))
  t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(days)] for ds,rv in axes]).T
  sub=raw[(raw.date>=pd.Timestamp(days[0]))&(raw.date<=pd.Timestamp(days[-1]))]
  yield meta,days,sub,axes,(None,None,None,None,t),matrices
 if save:
  assert len(signatures)==1080
  for tag,rows in [('params',params),('counts',caps),('freeze',signatures)]:write(tag,rows)
  print(pd.DataFrame(params).groupby('rule').agg(dict(weight='max',theta='mean')))
  print('PASS',len(signatures),len(params),len(caps))
if __name__=='__main__':
 for _ in generate(True):pass
