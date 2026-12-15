from score657 import *
freeze=load(D/'freeze657.csv')
idx=0;counts=[]
for key,dates,raw,axes,pack,F in generate():
 for j,h in enumerate(H):
  f=F[h][:,:,1];g=F[h][:,:,5]
  for k,r in enumerate(RULES):
   assert sha(F[h][:,:,k])==freeze.sha256[idx];idx+=1
  d=f/g-1
  for i,name in enumerate(NAMES):
   a=pack[1][0,:,17*j+i]
   counts.append(dict(**key,h=h,ticker=name,n=len(d),down=(d[:,i]>0).sum(),up=(d[:,i]<0).sum(),minimum=d[:,i].min(),maximum=d[:,i].max(),shape=np.max(np.abs(d[:,i]+a)),lower=-a.max()))
assert idx==810
t=pd.DataFrame(counts)
write('geometry',counts)
print(t.groupby(['branch','block']).agg(dict(n='sum',down='sum',up='sum',minimum='min',maximum='max',shape='max',lower='min')))
print('PASS')
