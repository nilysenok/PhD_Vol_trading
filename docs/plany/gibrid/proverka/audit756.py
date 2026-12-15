from pre756 import *
seal('PREFREEZE756.txt')
assert (D/'PRE756_0.txt').read_bytes()==(D/'PRE756_1.txt').read_bytes()
for tag,key in [('support',['branch','block','signal']),('gate',['branch','signal'])]:
 def sort(p):return load(p).set_index(key,verify_integrity=True).sort_index()
 a=sort(D/f'{tag}756.csv');b=sort(P/f'early_756/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index)
 for col in a:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
