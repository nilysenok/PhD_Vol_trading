from run811 import *
seal('FREEZE811.txt')
assert (D/'RUN811_0.txt').read_bytes()==(D/'REPLAY811_0.txt').read_bytes()
for tag,k in [('detail',['block','ticker','phase']),('blocks',['block']),('gate',['channel'])]:
 def table(p):return load(p).set_index(['branch']+k,verify_integrity=True).sort_index()
 a=table(D/f'{tag}811.csv');b=table(P/'early_811'/f'{tag}.csv')
 pd.testing.assert_frame_equal(a,b,check_exact=True,check_like=True)
 print(tag,len(a),'PASS')
print('PASS')
