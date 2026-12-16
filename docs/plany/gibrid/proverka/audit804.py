from run804 import *
seal('FREEZE804.txt')
assert (D/'RUN804_0.txt').read_bytes()==(D/'REPLAY804_0.txt').read_bytes()
for tag,key in [('summary','branch block h'),('personal','branch block h source ticker'),('pairs','branch block h first second'),('decision','branch h rule')]:
 def data(p):return load(p).set_index(key.split(),verify_integrity=True).sort_index()
 a=data(D/f'{tag}804.csv');b=data(P/f'early_804/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b))
 for col in a:
  if col in 'm H minus plus max_m max_p eff_m eff_p left_m left_p before after'.split():
   x=a[col].to_numpy();y=b[col].to_numpy();d=abs(x-y)
   print(tag,col,d.max(),a.index[d.argmax()],sum(d>1e-11))
   assert (d<=1e-11*np.maximum(1,np.minimum(abs(x),abs(y)))).all()
  else:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
