from run727 import *
frozen('FREEZE727.txt')
for tag,keys in [('sums','branch block h ticker axis key law'),('path','branch v law h'),('end','branch law h'),('gate','law')]:
 def table(p):return load(p).set_index(keys.split(),verify_integrity=True).sort_index()
 l,r=table(D/f'{tag}727.csv'),table(P/f'early_727/{tag}.csv')
 assert set(l)==set(r) and l.index.equals(r.index)
 r=r[l.columns];num=l.select_dtypes(include=float).columns
 pd.testing.assert_frame_equal(l.drop(columns=num),r.drop(columns=num),check_exact=True,check_dtype=False)
 print(tag,len(l),abs(l[num]-r[num]).max() if len(num) else 'exact')
 if len(num):np.testing.assert_allclose(l[num].values,r[num].values,rtol=0,atol=1.e-9)
print('PASS')
