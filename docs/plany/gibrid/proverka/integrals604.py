"""Cross-check every depth by counting surviving heights, without enumerating pairs."""
from score604 import *
D0=load(D/'dates604.csv.gz')
def choose2(n):return n*(n-1)//2
def area(e,heights):
 cuts=sorted({0.,e}|{h for h in heights if 0.<h<e})
 vals=np.zeros(3)
 for l,r in zip(cuts,cuts[1:]):
  above=sum(h>=r for h in heights);below=len(heights)-above
  vals+=(r-l)*np.array([choose2(above),above*below,choose2(below)])/120
 return vals
peak=0.;n=0
for key,frame in D0.groupby(['branch','block','h','v']):
 sides=frame[['S','G','I','HS','HG','HI','VS','VG','VI']].values
 evec=frame.E.to_numpy()
 assert (frame.complete==choose2(len(frame)-1)).all()
 assert np.all(sides[evec==0]==0)
 for j in np.flatnonzero(evec):
  n+=1
  e=evec[j];v=np.delete(evec,j)
  m=fsum(v)/max(1,(v>0).sum())
  alt=np.concatenate([area(e,h) for h in [v,(v>0)*e,(v>0)*m]])
  peak=max(peak,abs(alt-sides[j]).max())
  np.testing.assert_allclose(alt,sides[j],atol=1.e-11,rtol=1.e-10)
print('PASS all',len(D0),'positive excess',n,'max',peak)
