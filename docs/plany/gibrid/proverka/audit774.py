from run774 import *
seal('FREEZE774.txt')
assert (D/'RUN774_0.txt').read_bytes()==(D/'REPLAY774_0.txt').read_bytes()
for tag,key in [('files',['branch']),('annual',['branch','ticker','year']),('support',['branch','block','h','signal']),('gate',['branch','h','signal'])]:
 def sort(p):
  t=load(p)
  return t.set_index(key,verify_integrity=True).sort_index()
 a=sort(D/f'{tag}774.csv');b=sort(P/f'early_774/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index),(set(a)^set(b))
 for col in a:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
