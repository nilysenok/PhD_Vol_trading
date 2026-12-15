from pre761 import *
seal('PREFREEZE761.txt')
assert (D/'PRE761_0.txt').read_text().endswith('STOP\n')
for tag,key in [('support',['branch','block','h']),('gate',['branch','h'])]:
 def sort(p):return load(p).set_index(key,verify_integrity=True).sort_index()
 a=sort(D/f'{tag}761.csv');b=sort(P/f'early_761/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index)
 for col in a:assert a[col].equals(b[col]),(col,a[col].compare(b[col]))
 print(tag,len(a),'PASS')
print('PASS')
