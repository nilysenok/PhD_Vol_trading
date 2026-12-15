from run798 import *
seal('FREEZE798.txt')
assert (D/'RUN798_0.txt').read_bytes()==(D/'REPLAY798_0.txt').read_bytes()
for tag,key in [('detail','branch block ticker'),('blocks','branch block'),('gate','branch channel')]:
 def data(p):return pd.read_csv(p,dtype=str,keep_default_na=False).set_index(key.split(),verify_integrity=True).sort_index()
 a=data(D/f'{tag}798.csv');b=data(P/f'early_798/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b))
 for col in a:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
