from core664 import *
from itertools import product
import unittest
def play(seq):
 x=[0]+[int(c=='1') for c in seq];r=[0]+[c=='r' for c in seq]
 return E('a',0,*walk(x,r,[1]+[c!='?' for c in seq],4))
class Wait(unittest.TestCase):
 def test_complete(self):
  for seq in product('01r',repeat=4):
   s=''.join(seq).split('r')[0]
   l=s.find('1')+1
   d=len(s)-l+1 if l else 0
   if l and '0' in s[l:]:d=s.index('0',l)-l+1
   e=play(seq)
   assert e.l==l and e.d==d
   for j in range(1,5):
    v=bounds(e,j,4)
    assert v[::2]==[int(l==j),int(l<=j<l+d),F(int(l<=j<l+d),d or 1)]
 def test_intervals(self):
  for a in range(4):
   for seq in product('01r',repeat=a):
    e=play(seq);gap=play(seq+('?',))
    for j in range(1,5):
     v=[bounds(play(seq+suffix),j,4)[::2] for suffix in product('01r',repeat=4-a)]
     b=[m(x) for x in zip(*v) for m in (min,max)]
     assert b==bounds(e,j,4)==bounds(gap,j,4)
 def test_final(self):
  assert play('0001')[2:]==(4,4,1,'end')
  assert play('0110')[2:]==(4,2,2,'exit')
  assert play('001r')[2:]==(4,3,1,'replace')
  assert walk([0,1],[0,1],[1,1])==(1,0,0,'replace')
  assert walk([0]*45+[1],[0]*46,[1]*46)==(44,0,0,'end')
 def test_trigger(self):
  x=np.zeros((8,17),int);x[1:,0:8]=1;x[2,14]=-1;x[5]=0;x[6]=1
  valid,b=starts(x)
  assert not b[1,:8].any() and b[1,8:].all() and not b[2:6].any() and b[6].all()
  e,joint=decode(None,x)
  assert len(e)==9 and all(i.reason=='gap' and i.a==0 for i in e) and sum(joint.values())==17
 def test_lag(self):
  d=BAD+np.arange(-24,30)
  x=pd.DataFrame(dict(ticker='IRAO',date=d,rv=1.e-12))
  x.loc[23,'rv']=1.5e-12
  v=statuses(x,d[-1])[1][:,3]
  assert not (v[:22]>=0).any() and v[22]==0 and v[23]==1 and (v[24:47]==-1).all() and v[47]==0
  x.loc[48,'rv']=0
  assert (statuses(x,d[-1])[1][48:,3]==-1).all()
 def test_hazards(self):
  e=[play('1'),play('0'),play('r')._replace(origin=1)]
  u=list(hazards(risk(e),True));v=list(hazards(risk(e)))
  assert v[0][1]==F(1,3) and u[0][1]==F(1,4) and u[0][4]==F(1,2)
  assert all(t is None for t in u[1][1:])
  z=list(hazards(risk([play('r')])))
  assert z[0][4] is None and z[1][-3:]==(0,0,0)
  assert list(hazards(risk([])))[0][1:]==(None,)*7
  assert not stats([],2,risk([]))['ok']
 def test_renew(self):
  x=np.zeros((4,17),int);x[1,1:9]=1;x[3]=1
  e,joint=decode(None,x)
  assert joint[NAMES[0]]==1 and e[0].reason=='replace' and e[0].a==2
if __name__=='__main__':unittest.main()
