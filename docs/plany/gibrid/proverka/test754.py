from test753 import *
from core754 import *
class CheckNew(unittest.TestCase):
 def test_emp(self):
  s=np.array([testdate('2016-06-30')])
  t=np.array([s[0]-200,s[0]-196,s[0]-111])
  fall=np.zeros((1,3))
  assert not (weekday(t)==weekday(s)).any()
  np.testing.assert_equal(empirical754(t,s,1,fall),stamp(s[:,None]+np.array([4,85])).mean(1))
  np.testing.assert_equal(empirical754(t[:1],s,1,fall),fall)
 def test_tree(self):
  p=list(map(Fraction,['1/2','1/3','2/5','1/10']))
  lab=[0,-1,2,1];fixed={1:1,2:0,3:-1}
  for h,got in project(p,lab,fixed,list(fixed)).items():
   ans=[Fraction(0)]*3
   for path in product([0,1],repeat=4):
    w=Fraction(1)
    for t,b in zip(p,path):w*=t if b else 1-t
    j=lab[np.flatnonzero(path)[h-1]] if sum(path)>=h else fixed[h]
    if j>=0:ans[j]+=w
   np.testing.assert_equal(got,list(map(float,ans)))
 def test_before(self):
  s=testdate('2015-12-20')+np.arange(30)
  t=np.arange(s[0]-150,s[-1]+25)
  cal=[t,t[::3]]
  b=build(s,cal,s[0])
  for z in [[q[q<s[0]] for q in cal],[np.r_[q[q<s[0]],s+40] for q in cal]]:
   out=build(s,z,s[0])
   for h in H:np.testing.assert_equal(out[h],b[h])
  assert abs(b[1][:,1,:,3]-b[1][:,1,:,4]).max()>.01
  with self.assertRaises(ValueError):build(s,cal,t[0])
if __name__=='__main__':unittest.main()
