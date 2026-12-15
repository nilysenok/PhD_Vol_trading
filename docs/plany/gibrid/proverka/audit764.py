from pre764 import *
seal('PREFREEZE764.txt')
assert (D/'PRE764_0.txt').read_text().endswith('PASS\n')
for tag,key in [('support',['branch','block','h','signal']),('gate',['branch','h'])]:
 def sort(p):return load(p).set_index(key,verify_integrity=True).sort_index()
 a=sort(D/f'{tag}764.csv');b=sort(P/f'early_764/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index)
 for col in a:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
