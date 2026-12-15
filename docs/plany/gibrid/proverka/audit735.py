from run735 import *
subprocess.run(['shasum','-a','256','-c','FREEZE735.txt'],cwd=D,check=True)
for tag,keys in [('pairs',['d']),('values',['d','ticker']),('profile',['spec','part','ticker']),('summary',['n'])]:
 def frame(path):
  return pd.read_csv(path,dtype=str,keep_default_na=False).set_index(keys,verify_integrity=True).sort_index()
 l=frame(D/f'{tag}735.csv')
 r=frame(P/'early_735'/f'{tag}.csv')
 pd.testing.assert_frame_equal(l,r,check_like=True,check_exact=True)
 print(tag,len(l),l.size,'non-key', 'identical bytes',(D/f'{tag}735.csv').read_bytes()==(P/'early_735'/f'{tag}.csv').read_bytes())
print('PASS')
