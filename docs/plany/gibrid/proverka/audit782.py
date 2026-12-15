from run782 import *
seal('FREEZE782.txt')
assert (D/'RUN782_1.txt').read_bytes()==(D/'REPLAY782_0.txt').read_bytes()
for tag,key in [("main","branch block h channel part"),("names","branch block h part ticker"),('gate','branch h channel part')]:
 def sort(p):return pd.read_csv(p,dtype=str,na_filter=False).set_index(key.split(),verify_integrity=True).sort_index()
 a=sort(D/f'{tag}782.csv');b=sort(P/f'early_782/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b))
 for col in a:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
