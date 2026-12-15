from pre791 import *
seal('PREFREEZE791.txt')
assert (D/'PRE791_0.txt').read_bytes()==(D/'PREPLAY791_0.txt').read_bytes()
for tag,keys in [('support',['branch','block','h']),('gate',['branch','h'])]:
 def data(p):return load(p).set_index(keys,verify_integrity=True).sort_index()
 a=data(D/f'{tag}791.csv');b=data(P/f'early_791/{tag}.csv')
 pd.testing.assert_frame_equal(a,b,check_exact=True)
 print(tag,len(a),'PASS')
print('PASS')
