from run792 import *
seal('FREEZE792.txt')
assert (D/'RUN792_0.txt').read_bytes()==(D/'REPLAY792_0.txt').read_bytes()
for tag,key in [('detail','branch block h ticker'),('summary','branch block h channel'),('gate','branch h channel')]:
 def data(p):return pd.read_csv(p,dtype=str,keep_default_na=False).set_index(key.split(),verify_integrity=True).sort_index()
 a=data(D/f'{tag}792.csv');b=data(P/f'early_792/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b))
 for col in a:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
