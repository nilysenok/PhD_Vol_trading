from core737 import *
import unittest
class T(unittest.TestCase):
 def test_scatter(self):
  data=[({i,i+1},i//3,(i,0),(3*i+5,F(1)),(None,None)) for i in range(9)]
  c=decompose(data,0,0)
  assert c['total']==c['within']==3 and c['inpart']+c['outpart']==3
  assert decompose(data,1,0)['total'] is None
  assert decompose(data,0,1)['within']==0
  assert score(data,'C')[0]['undefined']==10
  assert score(data,'I')[0]['common']==0 and score(data,'I')[0]['changes'] is None
  for ch in 'CBI':assert not score([],ch)[0]['passed']
 def test_cells(self):
  a=[1,0,1,0]*4+[1];b=[1,1,0,0]*4+[0]
  r=[int(10**9*(4+x-2*y)) for x,y in zip(a,b)]
  assert cell(r,a,b)==0
  assert cell([t+x*y*10**9 for t,x,y in zip(r,a,b)],a,b)==1
  assert cell(r,a,[0]*17) is None
  c=list(range(17));u=[i*1000 for i in c]
  assert response(u,c)[1]==1 and response([k+42 for k in u],c)[1]==1
 def test_exclude(self):
  d=[({i,i+1},0,(i,i%3),(i,0),(F(i+1),F(i))) for i in range(22)]
  r=score(d,'I')[0]
  assert r['dates']==23 and r['firstmin']==r['firstmax']=='0' and r['passed']==1
  r=score(d,'C')[0]
  assert r['delta']>0 and not r['support']
 def test_cuts(self):
  d=np.arange('2014-10-01','2015-03-01',dtype='datetime64[D]')
  ax=[(d,2+np.sin(i+np.arange(len(d)))) for i in range(17)]
  for s in d[-20:]:
   a=flags(ax,s)
   assert a==flags([(x[x<s],y[x<s]) for x,y in ax],s)
   assert a==flags([(x,np.where(x<s,y,10.)) for x,y in ax],s)
if __name__=='__main__':unittest.main()
