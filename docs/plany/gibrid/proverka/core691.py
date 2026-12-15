from core592 import BAD,H,NAMES,np
import hashlib
def digest(a):return hashlib.sha256(a.tobytes(order='C')).hexdigest()
def invert(day,cal,edge,F):
 u=day[day<edge]
 assert len(cal)==17 and len(u)==len(set(u))
 assert np.all(u[1:]>u[:-1])
 A=np.full((len(u),17,3),-1,dtype='<i8')
 Q=np.full_like(A,-1)
 for i,d in enumerate(cal):
  d=d[d<edge]
  assert np.all(d[1:]>d[:-1])
  idx=d.searchsorted(np.datetime64('2015-01-01'))
  z=d[idx:]
  sid=u.searchsorted(z)
  np.testing.assert_equal(u[sid],z)
  for k,h in enumerate(H):
   ix=np.arange(max(0,len(z)-h))
   if NAMES[i]=='IRAO':ix=ix[z[ix+h]!=BAD]
   v=sid[ix+h]
   assert len(set(v))==len(v)
   A[v,i,k]=sid[ix]
   Q[sid[ix],i,k]=v
   np.testing.assert_equal(d[d.searchsorted(u[A[v,i,k]])+h],u[v])
 sel=np.flatnonzero((A>=0).all((1,2)))
 old=np.flatnonzero((Q>=0).all((1,2)))
 code=A[sel]
 ii,jj=np.indices((17,3))
 assert (code[:,:,2]<code[:,:,1]).all() and (code[:,:,1]<code[:,:,0]).all() and (code[:,:,0]<sel[:,None]).all()
 np.testing.assert_equal(Q[code,ii,jj],np.broadcast_to(sel[:,None,None],code.shape))
 f=F[code,ii,jj]
 assert np.isfinite(F[:len(u)]).all() and np.all(F[:len(u)]>0)
 q=u.astype('datetime64[M]').astype('i8')//3
 targets=u[sel]
 info=dict(issued=len(u),unique=(A>=0).any((1,2)).sum(),complete=len(sel),first=str(targets[0]) if sel.size else '',last=str(targets[-1]) if sel.size else '',mixed=(code!=code[:,:1,:]).any((1,2)).sum(),cross=(q[code]!=q[sel,None,None]).any((1,2)).sum(),recent=(code[:,:,0].max(axis=1)>(old[-1] if old.size else -1)).sum(),sha=digest(code),active=len(sel)>=22)
 return info,targets,code,f,Q
def analyse(y,f):
 assert f.shape==(*y.shape,3) and np.all(y>=0) and np.isfinite(y).all()
 p,m,b=f.transpose(2,0,1)
 l=(m-b)/b;n=(p-m)/b;e=(y-p)/b;r=y/b-1
 eq=lambda x,z:np.testing.assert_allclose(x,z,atol=1.e-9,rtol=1.e-9)
 eq(l+n+e,r)
 out={a:np.mean(x*x) for a,x in zip('LNER',(l,n,e,r))}
 out.update({a:2*np.mean(x*z) for a,x,z in [('LN',l,n),('LE',l,e),('NE',n,e)]})
 eq(sum(x for k,x in out.items() if k!='R'),out['R'])
 for key,t in zip('LNE',(l,n,e)):
  out['common'+key]=np.mean(t.mean(1)**2)/out[key] if out[key] else np.nan
 def peers(t):return np.stack([np.delete(t,i,axis=1).mean(1) for i in range(17)],axis=1)
 s=peers(e);a=peers(l+n)
 eq(a,peers(p/b-1))
 if out['E']:eq((s*e).mean()/out['E'],(17*out['commonE']-1)/16)
 return out,dict(S=(s,e),V=(l,n),A=(a,e))
def stats(x,y):
 xx=x*x;yy=y*y;xy=x*y
 def cos(a,b,c):return c/(a*b)**.5 if a>0 and b>0 else np.nan
 xx0,yy0,xy0=map(np.mean,(xx,yy,xy))
 co=cos(xx0,yy0,xy0)
 w=np.abs(xy.sum(1));peak=w.max()/w.sum() if w.sum() else np.nan
 parts=[a.sum(1) for a in (xx,yy,xy)]
 valid=[]
 for j in range(len(x)):
  c=cos(*(a[:j].sum()+a[j+1:].sum() for a in parts))
  if np.isfinite(c):valid.append(c)
 assert all(abs(v)<=1+1e-9 for v in valid+[co] if np.isfinite(v))
 return dict(xx=xx0,yy=yy0,xy=xy0,cos=co,pos=(xy>0).mean(),neg=(xy<0).mean(),peak=peak,lo=min(valid,default=np.nan),hi=max(valid,default=np.nan))
