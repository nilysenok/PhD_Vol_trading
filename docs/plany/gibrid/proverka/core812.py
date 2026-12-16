from core811 import np,NAMES
def tile(active,u,v):
 def cnt(a):return a.sum((-2,-1),dtype=np.int64)
 n=cnt(active);p=cnt(active&u&v);a=cnt(active&u);b=cnt(active&v)
 lo=np.maximum(0,a+b-n);hi=np.minimum(a,b)
 w=hi-lo;d=n*p-a*b
 assert ((lo<=p)&(p<=hi)&((w>0)|(d==0))).all()
 return [n,a,b,p,w,d]
def phase(t):
 good=t[...,1]>=3
 ok=good[:,:,::2]&good[:,:,1::2]
 same=t[:,:,0,0][:,:,None]==t[:,:,0,0][:,None,:]
 same&=~np.eye(len(same[0]),dtype=bool)
 pair=ok[...,None]&ok.transpose(0,2,1)[:,None,:,:]&same[:,:,None,:]
 m=pair.sum(3)
 pair&=(m>=9)[...,None]
 r=t[...,2]
 x=r[...,None];y=r.transpose(0,2,1)[:,None,:,:]
 z=x*y*np.repeat(pair,2,axis=2)
 both=z!=0
 A=tile(both,x>0,y>0)
 a,b=x[:,:,0::2],x[:,:,1::2];c,d=y[:,:,0::2],y[:,:,1::2]
 before=(a==0)&(d==0)&(b*c!=0)&pair
 after=(b==0)&(c==0)&(a*d!=0)&pair
 L=tile(before|after,before,(before&(b==c))|(after&(a==d)))
 e=z*both.sum(-1,keepdims=True)-both*z.sum(-1,keepdims=True)
 assert not e.sum(-1).any()
 E=(e*e).sum((-2,-1))
 R=((e!=0).sum(-2)>=2).sum(-1)
 K=(e.sum(-2)**2).sum(-1)-E
 assert not K[R==0].any()
 return np.stack([(m>=9).sum(2),pair.sum((-2,-1)),*A,*L,E,R,K],axis=-1)
def transform(z):
 return np.stack([phase(z[:,:,k:48:3]) for k in range(3)],axis=2).astype('<i8')
def count(m):
 row=dict(days=len(m),live=np.count_nonzero(m[:,0]),pairs=m[:,0].sum(),donors=m[:,1].sum())
 flags=[]
 for k,n,col in [('A',2,'nuvpwd'),('L',8,'nuvpwd'),('C',14,'ERK')]:
  vals=m[:,n:n+len(col)]
  for label,a in zip(col,vals.T):row[k+label]=a.sum()
  nz,free,d=vals[:,[0,-2,-1]].T
  result=[int(g.sum()) for g in (nz>0,free>0,d>0,d<0)]
  row.update(zip([k+i for i in ['nz','free','plus','minus']],result))
  flags.append(row['live']>=22 and result[0]>=22 and result[1]>=2 and min(result[2:])>0)
 return row,flags
