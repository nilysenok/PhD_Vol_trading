from pre739 import *
A=P/'early_739'
def verify(tag,keys):
 def table(path):return load(path).set_index(keys.split(),verify_integrity=True).sort_index()
 l,r=table(D/f'{tag}739.csv'),table(A/f'{tag}.csv')
 assert set(l)==set(r) and l.index.equals(r.index)
 num=l.select_dtypes(include=float).columns
 pd.testing.assert_frame_equal(l.drop(columns=num),r.drop(columns=num),check_like=True,check_dtype=False,check_exact=True)
 if len(num):
  print((l[num]-r[num]).abs().max())
  np.testing.assert_allclose(l[num].values,r[num].values,rtol=0,atol=0,equal_nan=True)
 print(tag,len(l),'PASS')
if __name__=='__main__':
 frozen('PREFREEZE739.txt')
 verify('support','branch block h')
 verify('coverage','branch block ticker')
 verify('masks','branch block')
 verify('gate','branch h')
 print('PASS')
