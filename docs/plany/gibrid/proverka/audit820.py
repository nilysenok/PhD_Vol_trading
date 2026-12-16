from pre820 import *
seal('PREFREEZE820.txt')
assert (D/'RUN820_0.txt').read_bytes()==(D/'REPLAY820_0.txt').read_bytes()
for tag,key in [('support','branch block h channel'),('gate','branch h channel')]:
 def data(p):return load(p).set_index(key.split(),verify_integrity=True).sort_index()
 a=data(D/f'{tag}820.csv');b=data(P/f'early_820/{tag}.csv')
 pd.testing.assert_frame_equal(a,b,check_like=True,check_exact=True)
 print(tag,len(a),'PASS')
print('PASS')
