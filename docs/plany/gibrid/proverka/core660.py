"""K663. Within-session ordered tail of all cross-bar close returns."""
from core650 import *
from core592 import BAD
def adj(x,y):
 return .5*(np.dot(x[1:],y[:-1])+np.dot(x[:-1],y[1:]))
def perm(x,y):
 return (x.sum()*y.sum()-np.dot(x,y))/len(x)
def day(r,fail=False):
 assert np.isfinite(r).all()
 a=np.abs(r)
 n=len(a)
 q=np.dot(a,a)
 bv=np.pi/2*np.dot(a[1:],a[:-1])
 jump=max(q-bv,0.)
 neg=np.sum(r[r<0]**2)
 first=0. if n==0 else r[0]**2
 record=(n,q,bv,jump,neg,first)
 out=np.zeros(19)
 if n<4 or q==0 or fail:return out,record
 c=np.pi/(2*q)
 x=a[1:];y=np.maximum(-r[1:],0.)
 j=np.r_[np.arange(0,n-1,2),np.arange(1,n-1,2)]
 e=c*np.array([adj(x,x),a[0]*x[0],adj(x,y)])
 u=c*np.array([perm(x,x),a[0]*x.mean(),perm(x,y)])
 l=c*np.array([adj(x[j],x[j]),a[0]*x[1],adj(x[j],y[j])])
 out[:-1]=np.stack((e-u,l-u,e,np.full(3,jump/q),u,[first/q,e[0],neg/q]),1).ravel()
 out[-1]=1.
 assert abs(out[0]+out[6]+out[4]+out[10]-bv/q)<2.e-13
 return out,record
def trace(t,op,close):
 assert (np.diff(t)>np.timedelta64(0,'s')).all()
 for x in (op,close):assert np.isfinite(x).all() and (x>0).all()
 return t[1:].astype('datetime64[D]'),np.log(close[1:]/close[:-1])
def query(days,panel):
 ds,(matrix,details,_)=panel
 j=ds.searchsorted(days)-1
 assert (j>=0).all()
 return matrix[j],ds[j],details[j]
def check(days,panel):
 x,ds,g=query(days,panel)
 for k in (0,-1):
  for i,(ts,op,close) in enumerate(panel[1][2]):
   eligible=ts<days[k]
   t=ts[eligible].copy();price=close[eligible].copy()
   # Include exactly one physical previous close if it exists.
   first=max(0,t.searchsorted(ds[k])-1)
   d,r=trace(t[first:],op[eligible][first:].copy(),price[first:])
   z,a=day(r[d==ds[k]],NAMES[i]=='IRAO' and ds[k]==BAD)
   np.testing.assert_array_equal(x[k,i],z)
   np.testing.assert_array_equal(g[k,i],a)
 return x,ds,g
def winner(loss,s):
 controls=RULES[:5]+[s+k for k in 'LEGUC']
 return all(loss[s+'R']+1.e-10<loss[key] for key in controls)
