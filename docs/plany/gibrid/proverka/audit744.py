from pre744 import *
A=P/'early_744'
if __name__=='__main__':
 seal('PREFREEZE744.txt')
 keys=['branch','block','h']
 x,y=[load(p).set_index(keys,verify_integrity=True).sort_index() for p in (D/'support744.csv',A/'support.csv')]
 pd.testing.assert_frame_equal(x,y,check_like=True,check_dtype=False,check_exact=True)
 assert len(x)==54
 print('PASS')
