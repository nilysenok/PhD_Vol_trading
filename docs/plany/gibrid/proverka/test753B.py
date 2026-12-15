from precise753B import *
from test753 import *
class Exact(unittest.TestCase):
 def test_tree_exact(self):
  d=testdate('2016-01-29')
  prob=list(map(Fraction,['1/2','1/3','1/4','1/7','0','1']))
  attrs={d+t:(int(month(d+t)),[int(weekday(d+t)),int(7+month(d+t)%12)]) for t in range(10)}
  rows,n=locate(d,prob,attrs,[d,d+3,d+4,d+5],(1,2,3))
  for h in rows:
   g=m=tail=Fraction(0)
   for x in product((0,1),repeat=len(prob)):
    w=Fraction(1)
    for p,y in zip(prob,x):w*=p if y else 1-p
    z=[0]+[j+1 for j,t in enumerate(x) if t]
    if len(z)<=h:z=[0,3,4,5];tail+=w
    if z[h]-z[h-1]>=3:g+=w
    if attrs[d+z[h]][0]!=attrs[d+z[h-1]][0]:m+=w
   self.assertEqual([Fraction(rows[h][j],n) for j in [19,20,26]],[g,m,tail])
 def test_projection(self):
  s=np.arange(16400,16440);cal=[np.arange(16010,16650,2)]*2+[np.arange(16000,16650,3)]
  a=features(s,cal,16400,(1,5))
  assert a==features(s,[q[q<16400] for q in cal],16400,(1,5))
  assert a==features(s,[np.r_[q[q<16400],s] for q in cal],16400,(1,5))
  b=panel(s,cal,16400)
  for h,r in a.items():
   values=np.array([row for n,row in r for _ in range(n)],dtype=float).transpose(1,0,2)/float(SCALE)
   np.testing.assert_allclose(values[:,[2,0,1]],b[h],atol=1.e-13)
   z,w=projection(r)
   full=[(1,row) for n,row in r for _ in range(n)]
   old,_=projection(full)
   for u,v in zip(z,old):
    assert u['rank']==v['rank'] and u['without']==v['without'] and abs(u['rms']-v['rms'])<mp.mpf('1e-35')
if __name__=='__main__':unittest.main()
