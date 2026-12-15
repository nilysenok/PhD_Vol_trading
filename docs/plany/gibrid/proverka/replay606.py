"""Own K608 versus own K609, compare all A and verify both frozen sets."""
from score606 import *
import run605
a=load(D/'freeze605.csv')
b=load(D/'freeze606.csv')
assert (D/'freeze606_first.csv').read_bytes()==(D/'freeze606.csv').read_bytes()
print('frozen frames exact')
peak=0.;n=0;ident=0
for j,(old,new) in enumerate(zip(run605.generate(),generate())):
 assert old[0]==new[0]
 np.testing.assert_array_equal(old[1],new[1])
 for h in H:
  for rule in ['FA','RA','LA']:
   t=H.index(h)+3*j
   i=run605.RULES.index(rule);k=RULES.index(rule)
   x=old[-1][h][:,:,i];y=new[-1][h][:,:,k]
   assert sha(x)==a.sha256.iloc[t*17+i] and sha(y)==b.sha256.iloc[t*23+k]
   np.testing.assert_allclose(x,y,rtol=1.e-10,atol=1.e-14)
   n+=x.size;ident+=int(sha(x)==sha(y));peak=max(peak,abs(x-y).max())
assert j==17
print('PASS own K608 A',n,ident,peak)
