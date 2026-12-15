from run781 import *
seal('FREEZE781.txt')
assert (D/'RUN781_0.txt').read_bytes()==(D/'REPLAY781_0.txt').read_bytes()
for tag,key in [("main","branch block h channel"),("names","branch block h channel omit"),('gate','branch h channel')]:
 def sort(p):return pd.read_csv(p,dtype=str,na_filter=False).set_index(key.split(),verify_integrity=True).sort_index()
 a=sort(D/f'{tag}781.csv');b=sort(P/f'early_781/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b))
 for col in a:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
