from run815 import *
seal('FREEZE815.txt')
assert (D/'RUN815_0.txt').read_bytes()==(D/'REPLAY815_0.txt').read_bytes()
for tag,k in [('detail',['block','h','ticker']),('blocks',['block','h']),('gate',['h','channel'])]:
 def table(p):return load(p).set_index(['branch']+k,verify_integrity=True).sort_index()
 a=table(D/f'{tag}815.csv');b=table(P/'early_815'/f'{tag}.csv')
 pd.testing.assert_frame_equal(a,b,check_exact=True,check_like=True)
 print(tag,len(a),'PASS')
print('PASS')
