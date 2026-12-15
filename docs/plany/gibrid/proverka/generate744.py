from audit744 import *
def digest(f):return hashlib.sha256(f.astype('<f8',copy=False).tobytes()).hexdigest()
def generate():
 seal('PREFREEZE744.txt')
 assert (D/'AUDIT744_0.txt').read_text().endswith('PASS\n')
 support=load(D/'support744.csv').set_index(['branch','block','h'])
 for meta,cal,s,cut in stream():
  bk,tails=law(cal,s,cut)
  for ix in [0,-1]:
   clipped=[ds[ds<s[ix]] for ds in cal]
   p,t=law(clipped,s[[ix]],cut)
   for h in H:
    np.testing.assert_equal(bk[h][[ix]],p[h])
    np.testing.assert_equal(tails[h][[ix]],t[h])
  for h in H:
   rec,a=calendar(cal,s,cut,h)
   assert support.loc[meta['branch'],meta['block'],h].to_dict()==rec
   for j,mark in enumerate(marks):
    for k,rule in enumerate(rules):
     mat=bk[h][:,:,j,k,:]
     yield dict(**meta,h=h,marker=mark,rule=rule),s,mat,bk[h][:,:,j,2,:],a,tails[h][:,:,k].max()
