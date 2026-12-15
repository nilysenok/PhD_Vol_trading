from core690 import *
import unittest
def mock():
 return {date(y,m,10):(date(y,m,11),{y:[-1,1,7],y+1:[0,2,2,4]}) for y in range(2014,2019) for m in (3,6,9,12)}
class Checks(unittest.TestCase):
 def test_calendar(self):
  D=mock();k=min(D)
  t=unlock(D[k][0])
  assert not available(D,t) and available(D,t+timedelta(microseconds=1))==[k]
  assert not valid(datetime(2014,12,31,5,tzinfo=UTC),2014)
  assert morning(k).hour==5 and morning(date(2015,1,1)).hour==6
 def test_late(self):
  D=mock();k=min(D)
  D[k]=(date(2014,6,20),D[k][1])
  r=active(D,date(2015,1,1))
  assert not any(d==k for d,c in r) and (date(2014,6,10),'V') not in r
 def test_gap(self):
  D=mock();del D[date(2014,12,10)]
  assert (date(2015,3,10),'V') not in active(D,date(2016,1,1))
  D[date(2015,3,10)][1].pop(2016)
  assert (date(2015,3,10),'A') not in active(D,date(2016,1,1))
 def test_exact(self):
  assert stats([-1,1,1,8])[2:]==(2,1,-2)
  assert distance([0,2],[0,2])==(0,4)
  assert distance([-1,1,2],[5,7,8])==(0,F(6))
  assert distance([0,0],[1,2,3])==(F(2,3),F(2,3))
  assert features(mock(),date(2015,3,10),'V',date(2014,12,10),0)[0]==6
  assert [x+r*(x%2) for r in (-1,1) for x in [-1,1]]==[-2,0,0,2]
 def test_rank(self):
  assert rank([])==0 and rank([[1,0,2],[0,1,3],[1,2,8]])==2
  assert rank([[1,0,2],[0,1,3],[1,2,8+F(1,10**70)]])==3
 def test_complete(self):
  D=mock();e,s=pipeline(D)
  assert len(s)==54 and len(e)==94
  k=date(2014,12,10)
  assert max(active(D,date(2016,1,1))[k,'S'])==date(2014,12,30)
  assert max(active(D,date(2016,1,1))[k,'A'])==date(2015,3,12)
  assert not any(x['active'] for x in s)
  D[max(D)][1][2019]=[90]
  assert pipeline(D)[1]==s
if __name__=='__main__':unittest.main()
