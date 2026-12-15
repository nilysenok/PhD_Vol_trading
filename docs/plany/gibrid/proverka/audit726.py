from run726 import *
frozen('FREEZE726.txt')
src=P/'early_726'
def pair(tag,keys):
 def fetch(p):return load(p).set_index(keys.split(),verify_integrity=True).sort_index()
 l,r=fetch(D/f'{tag}726.csv'),fetch(src/f'{tag}.csv')
 assert set(l)==set(r) and l.index.equals(r.index)
 r=r[l.columns];num=l.select_dtypes(include=float).columns
 pd.testing.assert_frame_equal(l.drop(columns=num),r.drop(columns=num),check_exact=True,check_dtype=False)
 if len(num):
  print(tag,len(l),'max',abs(l[num]-r[num]).max().max())
  np.testing.assert_allclose(l[num].values,r[num].values,rtol=0,atol=1.e-9)
 else: print(tag,len(l),'exact')
 return l,r
tag='branch block h ticker'
pair('calendar',tag)
pair('gate','h law field direction')
a,b=pair('summary',tag)
g,h=pair('groups',tag+' axis key')
x,y=pair('theory','law')
for law in x.index:
 for key in 'ABH':
  for col in [key,key+'min',key+'max']:
   for sign in (-1,1):
    np.testing.assert_equal((sign*(a[col]-x.at[law,key])>1.e-10).values,(sign*(b[col]-y.at[law,key])>1.e-10).values)
   for sign in (-1,1):
    np.testing.assert_equal(((g.n>=2)&(sign*(g[key]-x.at[law,key])>1.e-10)).values,((h.n>=2)&(sign*(h[key]-y.at[law,key])>1.e-10)).values)
print('threshold crossings 0')
print('PASS')
