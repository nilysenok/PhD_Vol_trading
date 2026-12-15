from pre725 import *
A=P/'early_725'
def verify(tag,keys):
 def table(path):return load(path).set_index(keys.split(),verify_integrity=True).sort_index()
 l,r=table(D/f'{tag}725.csv'),table(A/f'{tag}.csv')
 pd.testing.assert_frame_equal(l,r,check_like=True,check_dtype=False,check_exact=True)
 print(tag,len(l),'PASS')
if __name__=='__main__':
 frozen('PREFREEZE725.txt')
 verify('support','branch block ticker')
 verify('gate','branch')
 print('PASS')
