from template740 import *
def generate(save=False):
 frozen('PREFREEZE740.txt');frozen('SYNTH740.txt')
 assert (D/'AUDIT740_0.txt').read_text().endswith('PASS\n')
 ref=load(D/'support740.csv').set_index(['branch','block','h'])
 caps=[];signatures=[];params=[]
 for meta,days,z,parent,cuts,axes,raw,m,digest in paired():
  assert digest==load(D/'masks740.csv').set_index(['branch','block']).at[tuple(meta.values()),'sha256']
  br,blk=meta.values()
  if blk=='2015Q1':memory={h:[] for h in H}
  records=coverage(meta,days,m)
  matrices={}
  for k,h in enumerate(H):
   f=parent[h][:,:,1]
   X=features(m,z,f,h)
   sol=projection(memory[h])
   days0=ref.at[(br,blk,h),'training_days']
   assert sol[3][0]['training_days']==days0
   if days0:assert np.datetime64(sol[3][0]['last'])<days[0]
   price,nclip=issue(X,f,m[0],sol)
   for ix,alt,mm in cuts:
    part=features(mm,alt,f[[ix]],h)
    np.testing.assert_equal(part,X[[ix]])
    np.testing.assert_equal(issue(part,f[[ix]],mm[0],sol)[0],price[[ix]])
   for entry,w in zip(sol[3],nclip):params.append(dict(**meta,h=h,clipped=int(w),**entry))
   g=np.concatenate((parent[h],price),axis=2)
   assert g.shape==(len(days),17,15) and np.isfinite(g).all() and (g>0).all()
   matrices[h]=g
   for j,rule in enumerate(RULES):
    mat=g[:,:,j]
    if j>=5:
     np.testing.assert_equal(mat[~m[0]],f[~m[0]])
     if days0<22:np.testing.assert_equal(mat,f)
     for i,ticker in enumerate(NAMES):
      caps.append(dict(**meta,h=h,rule=rule,ticker=ticker,observed=len(days),different=int((abs(mat[:,i]-f[:,i])>1.e-14+1.e-10*f[:,i]).sum())))
    signatures.append(dict(**meta,h=h,rule=rule,days=len(days),sha256=sha(mat)))
   if 'Q' in blk:
    y,v,use=target(axes,days,m[0],h)
    j,i=np.nonzero(use)
    assert (days[j]<v[use]).all()
    memory[h].append((days[j],i,v[use],y[use]/f[use],X[use]))
  t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(days)] for ds,rv in axes]).T
  sub=raw[(raw.date>=pd.Timestamp(days[0]))&(raw.date<=pd.Timestamp(days[-1]))]
  yield meta,days,sub,axes,(None,None,None,None,t),matrices
 if save:
  assert len(signatures)==810
  for tag,rows in [('params',params),('counts',caps),('freeze',signatures)]:write(tag,rows)
  print(pd.DataFrame(params).groupby('rule').agg(dict(rank='max',kkt='max',clipped='sum',identified='sum')))
  print('PASS',len(signatures),len(params),len(caps))
if __name__=='__main__':
 for _ in generate(True):pass
