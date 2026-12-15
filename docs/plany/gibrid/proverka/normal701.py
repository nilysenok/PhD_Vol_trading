from audit701 import *
def verify(primary):
 def data(tag):
  return load(P/'early_701'/(tag+'.csv') if primary else D/(tag+'701.csv'))
 co=data('coeff');a=data('audit').set_index(['branch','block','rule','h']).sort_index()
 m=verified('moments')
 m=m[m.channel=='S'].set_index(['branch','block','h','ticker']).sort_index()
 worst=deg=spec=tetra=0
 idx=co.set_index(['branch','block','h','rule','ticker']).sort_index()
 for (br,blk),tbl in data('networks').groupby(['branch','block']):
  nets={}
  for code,r in tbl.groupby('rule'):
   matrix=r.set_index(['i','j']).w
   assert matrix.index.is_unique and len(matrix)==136
   W=np.zeros((17,17))
   W[IJ]=matrix.reindex([(NAMES[i],NAMES[j]) for i,j in zip(*IJ)]).values
   W=W+W.T
   nets[code]=W
   eq(W.sum(),17);assert (W[IJ]>0).all()
   L=lap(W)
   for h in H:
    z=idx.loc[(br,blk,h,code),:].loc[list(NAMES)].b0.values
    t=m.loc[(br,blk,h),:].loc[list(NAMES)]
    g=t.g.values;B=t[[f'h{i}' for i in range(17)]].values
    b0=g.sum()/(22+B.sum())
    record=a.loc[br,blk,code,h]
    eq(z.mean(),b0)
    d=z-b0
    eq(d.dot(mul(L,d)),record.energy)
    err=mul(P0,mul(B,z)-g+22*(d+mul(L,d)))
    worst=max(worst,abs(err).max()/(1+abs(g).max()))
  for j in 'SVA':
   R,G,rot=[nets[j+c] for c in 'RGD']
   deg=max(deg,abs(G.sum(1)-R.sum(1)).max())
   spec=max(spec,abs(np.linalg.eigvalsh(lap(R))-np.linalg.eigvalsh(lap(rot))).max())
   v=np.log(G+EYE)
   tetra=max(tetra,np.ptp([v[a4,b4]+v[c4,d4],v[a4,c4]+v[b4,d4],v[a4,d4]+v[b4,c4]],axis=0).max())
 print('primary',primary,'residual degree spectrum tetra',worst,deg,spec,tetra)
 assert worst<=1.e-10 and deg<1.e-11 and spec<1.e-10 and tetra<1.e-10
for flag in (False,True):verify(flag)
print('PASS')
