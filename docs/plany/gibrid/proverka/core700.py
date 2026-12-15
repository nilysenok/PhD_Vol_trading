from core697 import *
def events(t,xp):
 assert np.isfinite(t).all() and np.isfinite(xp).all() and (t>0).all() and (xp>0).all()
 x=np.tanh(np.log(t/xp));d=x>eps
 return dict(S=d,V=x-x.mean(1,keepdims=True)>eps,A=(d.sum(2,keepdims=True)-d)==2)
def centres(n,sums,hits):
 a=(22+sums)/(22+n);b=(11+hits)/(22+n)
 assert np.min(a)>0 and b.min()>0 and b.max()<1
 return a,b
def sign3(x):return np.where(x>eps,1,np.where(x< -eps,-1,0))
def stats(r,c,a,b):
 assert len(r)>=2 and r.shape==c.shape and r.shape[1]==17
 values=(c-b)*(r-a)
 W=values.mean(0);p=c.mean(0);m=r.mean(0)
 J=((r-m)*c).mean(0)
 J[(p==1)|(p==0)]=0
 D=(p-b)*(m-a)
 assert abs(W-J-D).max()<1.e-10
 false=c&(r<=a)
 H=((a*(c-b))**2).mean(0)
 U=((c-.5)*(r-1)).mean(0)
 profile=dict(a=a,b=b,m=m,p=p,W=W,J=J,D=D,H=H,U=U,false_rate=false.mean(0),cost=-(false*values).mean(0),tail=np.maximum(r-2,0).mean(0))
 if (b==.5).all() and (a==1).all():eq(W,U)
 for k,x in profile.items():profile[k]=np.r_[x,x.mean()]
 days=np.column_stack([values,values.mean(1)])
 rem=days.sum(0)
 profile.update(lo=(rem-days.max(0))/(len(r)-1),hi=(rem-days.min(0))/(len(r)-1))
 bound=np.sqrt(np.mean((m-a)**2)*np.mean((p-b)**2))
 assert abs(D.mean())<=bound+1e-10
 assert np.isfinite(np.array(list(profile.values()))).all()
 signs=np.array([sign3(profile[k]) for k in ('W','J','lo')])
 quarter=dict(bound=bound,margin=abs(profile['W'][-1])-profile['tail'][-1],opposite=int(np.sum(signs[0,:17]*signs[1,:17]==-1)))
 for k,row in zip(('W','J','lo'),signs):
  quarter[k]=int(row[-1]==1)
  quarter['n'+k.lower()]=int(sum(row[:17]==1))
 return profile,quarter,(signs==1).all(0)
def assess(branch,year,n,sums,hits,ix,r,codes):
 profiles=[];rows=[];annual=[]
 for ch,c in codes.items():
  A,B=centres(n,sums,hits[ch])
  for j,h in enumerate(H):
   ok=np.ones(18,bool)
   for q in range(4):
    mask=ix==q
    p,d,y=stats(r[mask,:,j],c[mask,:,j],A[:,j],B[:,j])
    ok &= y
    key=dict(branch=branch,quarter=f'{year}Q{q+1}',h=h,channel=ch)
    rows.append(dict(**key,**d))
    for i,name in enumerate((*NAMES,'ALL')):
     profiles.append(dict(**key,ticker=name,n=n,**{k:x[i] for k,x in p.items()}))
   count=int(sum(ok[:17]))
   annual.append(dict(branch=branch,year=year,h=h,channel=ch,personal=count,common=int(ok[-1]),enough=int(count>=9)))
 return profiles,rows,annual
