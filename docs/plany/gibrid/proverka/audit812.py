from run812 import *
seal('FREEZE812.txt')
assert (D/'RUN812_0.txt').read_bytes()==(D/'REPLAY812_0.txt').read_bytes()
for tag,k in [('detail',['block','ticker','phase']),('blocks',['block']),('gate',['channel'])]:
 def table(p):return load(p).set_index(['branch']+k,verify_integrity=True).sort_index()
 a=table(D/f'{tag}812.csv');b=table(P/'early_812'/f'{tag}.csv')
 pd.testing.assert_frame_equal(a,b,check_exact=True,check_like=True)
 print(tag,len(a),'PASS')
print('PASS')
