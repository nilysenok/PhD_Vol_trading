from run780 import *
seal('FREEZE780.txt')
assert (D/'RUN780_0.txt').read_bytes()==(D/'REPLAY780_0.txt').read_bytes()
for tag,key in [('clock','branch block h'),('moment','branch block h channel'),('gate','branch h channel')]:
 def sort(p):return pd.read_csv(p,dtype=str,na_filter=False).set_index(key.split(),verify_integrity=True).sort_index()
 a=sort(D/f'{tag}780.csv');b=sort(P/f'early_780/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b))
 for col in a:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
