from run785 import *
frozen('FREEZE785.txt')
assert (D/'RUN785_0.txt').read_bytes()==(D/'REPLAY785_0.txt').read_bytes()
errors=0
for tag,index in [('support','branch block kind'),('detail','branch block h kind ticker'),('summary','branch h kind scope'),('gate','branch h kind')]:
 def data(f):return load(f).set_index(index.split(),verify_integrity=True).sort_index()
 a=data(D/f'{tag}785.csv');b=data(P/f'early_785/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index)
 peak=0
 for k in a:
  z=abs(a[k]-b[k]);peak=max(peak,z.max())
  ix=z>1.e-8*np.maximum(1.,np.minimum(abs(a[k]),abs(b[k]))) if k in fields+['RN'] else z>0
  if ix.any():print(tag,k,ix.sum(),a[k][ix].head(3),b[k][ix].head(3));errors+=ix.sum()
 print(tag,len(a),peak)
assert not errors
print('PASS')
