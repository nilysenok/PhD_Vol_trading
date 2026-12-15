from run765 import *
seal('FREEZE765.txt')
assert (D/'RUN765_0.txt').read_bytes()==(D/'REPLAY765_0.txt').read_bytes()
for tag,key in [('files',['branch']),('annual',['branch','ticker','year']),('support',['branch','block','h','signal']),('gate',['branch','h','signal'])]:
 def sort(p):return load(p).set_index(key,verify_integrity=True).sort_index()
 a=sort(D/f'{tag}765.csv');b=sort(P/f'early_765/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b))
 for col in a:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
