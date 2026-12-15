from audit694 import *
co=load(D/'coeff694.csv').set_index(['branch','block','rule','h','part','ticker']).sort_index()
gt=load(D/'gate694.csv').set_index(['branch','block','channel','h','mode'])
key=['branch','block','channel','control']
us=load(D/'dist694.csv').set_index(key)
them=load(P/'early_694/distance.csv').set_index(key)
def centered(a):return a-a.mean(1,keepdims=True)
def calc(x,b,g):
 u=np.einsum('tni,pni->tnp',x,b)
 p=np.exp(u);p/=p.sum(1,keepdims=True)
 z=g[0]+g[1]*x[:,:,1].mean(1)+g[2]*x[:,:,3].mean(1)+g[3]*(x[:,:,2]**2).mean(1)
 return centered(np.log(p[:,:,0]+np.exp(z[:,None])*p[:,:,1]))
results=[]
for meta,row,sig,axes,v,ok,F,W in archive():
 if not ok.any():continue
 br,bl=meta.values()
 for c in 'SVA':
  vs=[]
  for j,h in enumerate(H):
   x=W[ok,:,j]
   b=np.stack([co.loc[(br,bl,c+'R',h,i)][['b0','bx','bz','bu']].to_numpy() for i in [0,1]])
   g,a=[gt.loc[(br,bl,c,h,l),['g0','g1','g2','g3']].to_numpy() for l in ['R','E']]
   base=calc(x,b,g)
   stated=calc(x,b,a)
   b[:,:,2:]=0
   reduced=calc(x,b,a)
   vs.append([abs(stated-base).max(),abs(reduced-base).max()])
  idx=(br,bl,c,c+'E')
  results.append([*np.max(vs,0),us.at[idx,'raw'],them.at[idx,'raw']])
r=np.array(results)
print('direct, omit z/u in E, ours, primary')
print(r[:3])
print(abs(r[:,0]-r[:,2]).max(),abs(r[:,1]-r[:,3]).max())
np.testing.assert_allclose(r[:,0],r[:,2],rtol=1.e-9,atol=1.e-9)
