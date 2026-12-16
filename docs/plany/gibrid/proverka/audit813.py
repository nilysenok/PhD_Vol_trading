from run813 import *
seal('FREEZE813.txt')
assert (D/'RUN813_0.txt').read_bytes()==(D/'REPLAY813_0.txt').read_bytes()
for tag,k in [('detail',['block','ticker']),('blocks',['block']),('gate',['channel'])]:
 def table(p):return load(p).set_index(['branch']+k,verify_integrity=True).sort_index()
 a=table(D/f'{tag}813.csv');b=table(P/'early_813'/f'{tag}.csv')
 pd.testing.assert_frame_equal(a,b,check_exact=True,check_like=True)
 print(tag,len(a),'PASS')
print('PASS')
