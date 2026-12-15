from core780 import NAMES,np
def matrix(a,b):
 x=np.asarray(a,dtype=object);y=np.asarray(b,dtype=object)
 R=x.T@y
 return R,len(x)*R-np.outer(x.sum(0),y.sum(0))
def layers(C):
 m=C.shape[0]
 row=C.sum(1);col=C.sum(0);s=sum(row);d=sum(C.diagonal())
 delta=row-col
 assert sum(delta)==0 and s==sum(col)
 common=np.array([s-d,m*d-s,*delta],object)
 reduced=np.empty((m+2,m),object)
 for j in range(m):
  u=s-row[j]-col[j]+C[j,j]
  v=d-C[j,j]
  reduced[0,j]=u-v;reduced[1,j]=(m-1)*v-u
  reduced[2:,j]=delta-C[:,j]+C[j,:]
  assert reduced[2+j,j]==0 and reduced[2:,j].sum()==0
 return common,reduced
def deleted(a,b,d,t,R):
 index={}
 for j,(early,late) in enumerate(zip(d,t)):
  assert early<late
  for i in [early,late]:index.setdefault(i,[]).append(j)
 x=a.sum(0);y=b.sum(0)
 for day,r in index.items():
  n=len(a)-len(r)
  c=R-a[r].T@b[r]
  yield day,n,n*c-np.outer(x-a[r].sum(0),y-b[r].sum(0))
def sign(z):return int(z>0)-int(z<0)
def study(a,b,d,t,tickers=NAMES):
 a=np.asarray(a,dtype=object);b=np.asarray(b,dtype=object)
 n,m=a.shape;assert b.shape==a.shape and len(d)==len(t)==n
 R,C=matrix(a,b)
 p=np.array([3*i-23 for i in range(m)],dtype=object)
 assert np.array_equal(matrix(a+p,b-2*p)[1],C)
 raw=layers(R)[0];full,jack=layers(C)
 nj=np.zeros(jack.shape,int);nt=np.zeros(m+2,int);left=[]
 for day,num,z in deleted(a,b,d,t,R):
  base,drop=layers(z)
  left.append(num)
  nt+=(num<2)|(full*base<=0)
  nj+=(num<2)|(full[:,None]*drop<=0)
 main=[];names=[]
 for j,key in enumerate(['X','I',*tickers]):
  failed=0;total=0
  for i,name in enumerate(tickers):
   if i==j-2:continue
   failed+=int(n<2 or jack[j,i]*full[j]<=0)
   names.append(dict(channel=key,omit=name,C=jack[j,i],TJ=int(nj[j,i])))
   total+=int(nj[j,i])
  assert total==nj[j].sum()-(nj[j,j-2] if j>=2 else 0)
  stable=sign(full[j]) if n>=2 and not(nt[j] or total or failed) else 0
  main.append(dict(channel=key,n=n,days=len(left),R=raw[j],C=full[j],T=nt[j],min_n=min(left,default=0),J=failed,TJ=total,Z=stable))
 return main,names
def judge(vals):
 z=list(map(sign,vals));outer=z[-1];w=z[:-1].count(outer) if outer else 0
 flags=[u for u in (-1,1) if outer==u and 4*z[:-1].count(u)>=3*(len(z)-1)]
 assert flags==([outer] if 4*w>=3*(len(z)-1) else [])
 return outer,w,sum(flags)
