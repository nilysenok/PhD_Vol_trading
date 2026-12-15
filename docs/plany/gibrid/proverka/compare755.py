from run755 import *
seal('FREEZE755.txt')
assert (D/'RUN755_0.txt').read_bytes()==(D/'REPLAY755_0.txt').read_bytes()
for tag,key in [('support',['branch','block','h','shift','form']),('gate',['branch','h','form'])]:
 def sort(p):return load(p).set_index(key,verify_integrity=True).sort_index()
 a=sort(D/f'{tag}755.csv');b=sort(P/f'early_755/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index)
 for col in a:
  assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
