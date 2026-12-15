from pre731 import *
A=P/'early_731'
def verify(tag,keys):
 def table(path):return load(path).set_index(keys.split(),verify_integrity=True).sort_index()
 l,r=table(D/f'{tag}731.csv'),table(A/f'{tag}.csv')
 assert set(l)==set(r) and l.index.equals(r.index)
 num=l.select_dtypes(include=float).columns
 pd.testing.assert_frame_equal(l.drop(columns=num),r.drop(columns=num),check_like=True,check_dtype=False,check_exact=True)
 if len(num):
  print((l[num]-r[num]).abs().max())
  np.testing.assert_allclose(l[num].values,r[num].values,rtol=1.e-9,atol=1.e-9,equal_nan=True)
 print(tag,len(l),'PASS')
if __name__=='__main__':
 frozen('PREFREEZE731.txt')
 verify('support','branch block h signal')
 verify('coverage','branch block h signal ticker')
 verify('gate','branch h signal')
 print('PASS')
