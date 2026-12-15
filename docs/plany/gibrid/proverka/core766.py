from core765 import U,NAMES,H,query,np,label
from core759 import factor
import mpmath as mp
mp.mp.dps=76
def rn(a,b):
 q,r=divmod(a,b)
 return q+int(2*r>b or (2*r==b and q%2))
def usable(x,k):
 return x[:,:,0]>0 if k=='l' else x[:,:,2]>=9 if k=='s' else x[:,:,1]==1
def design(x,k):
 n,f,m,b,c,C,D,Z,w,_,_,_,W,h,_,_,c1,_,z1,w1,_,_,_,W1,h1,S,s12,sc,sc12,se,se12,peer=map(int,x)
 row=[U,rn(U*n,24),rn(U*b,n),rn(U*c,n),C,h]
 if k=='l':return row,[c1,z1,h1],Z
 if k=='s':return row+[Z,rn(m*U,16),peer,se,se12],[s12,sc,sc12],S
 assert k=='w'
 return row+[w,Z,rn(w*Z,U)],[w1,z1,W1],W
def spectrum(g):
 v,T,keep=factor(g)
 r,Q,idx=factor(g[:-1,:-1])
 assert len(idx)<=len(keep)
 t=Q.T*g[:-1,g.cols-1]
 var=g[g.rows-1,g.cols-1]
 rem=var-sum(t[i]*t[i]/r[i] for i in idx) if len(keep)>len(idx) else 0
 return len(keep),len(idx),float(mp.sqrt(var)),float(mp.sqrt(rem))
def geometry(x,k):
 rows=[design(z,k) for z in x[usable(x,k)]]
 if not rows:return [(0,0,0,0.,0.)]*2
 a=np.array([weak+extra+[sig] for weak,extra,sig in rows],dtype=object)
 g=mp.matrix((a.T@a).tolist())/(len(rows)*U*U)
 w=list(range(len(rows[0][0])))+[g.rows-1]
 short=mp.matrix([[g[i,j] for j in w] for i in w])
 return [(len(rows),*spectrum(t)) for t in (short,g)]
def join(raw,jump):
 assert raw[['ticker','date']].equals(jump[['ticker','date']])
 z=raw.copy();z['j']=jump.jump
 assert ((z.j>=0)&(z.j<=z.rv)).all()
 return z
def settle(z,s,h):
 y,v,m=label(z,s,h)
 pos=np.zeros_like(m);ordn=np.zeros_like(m)
 for i,t in enumerate(NAMES):
  a=z[z.ticker==t]
  d=a.date.to_numpy(dtype='datetime64[D]')
  ix=d.searchsorted(s);ok=ix<len(d)-h
  ok[ok]&=(d[ix[ok]]==s[ok])&(d[ix[ok]+h]<=s[-1])
  idx=ix[ok]+h
  np.testing.assert_equal(v[ok,i],d[idx])
  np.testing.assert_equal(y[ok,i],a.rv.to_numpy()[idx])
  assert not (y[~ok,i]>0).any()
  j=a.j.to_numpy()[idx]
  pos[ok,i]=j>0;ordn[ok,i]=j<y[ok,i]
 return y,v,m,pos,ordn
def extract(s,v,ok,pos,ordn):
 t,i=np.where(ok)
 return (s[t],i,v[ok],pos[ok],ordn[ok])
def aggregate(parts,cut=None):
 if parts:
  t,i,v,p,o=[np.concatenate(col) for col in zip(*parts)]
 else:
  t=v=np.array([],dtype='datetime64[D]');i=np.array([],int);p=o=np.array([],bool)
 assert (t<v).all() and (cut is None or (v<cut).all())
 size=lambda x:np.unique(x).size
 rec=dict(days=size(t),names=size(i),zero=size(v[~p]),positive=size(v[p]),ordinary=size(v[o]))
 counts=np.stack([np.bincount(j,minlength=17) for j in [i,i[~p],i[p],i[o]]],axis=1)
 return rec,counts
def valid(r):
 return r['days']>=22 and r['names']>=9 and min(r[t] for t in ['zero','positive','ordinary'])>=2
