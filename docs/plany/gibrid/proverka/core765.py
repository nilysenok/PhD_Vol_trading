from math762 import *
U=10**12
signals={'L':7,'S':25,'W':12}
cols='n f m n00 n01 C D Z weight wC wD wZ W concentration a00 a01 aC aD aZ aw awC awD awZ aW aH S S12 SC SC12 SE SE12 SZ'.split()
def angles(a,b,f):
 q=a*a+b*b
 c=q*q-8*a*a*b*b if q else 1
 den=q*q if q else 1
 C=ratio(c*U,den)
 D=ratio((2*c*c-den*den)*U,den*den)
 w=ratio(U*f*10**8,f*10**8+550*q) if f>0 else 0
 return C,D,2*C-D-U,w,q
def vectors(row,f):
 main=[];near=[];m=n=0
 for j in range(0,48,4):
  a,b,c,d=row[j:j+4]
  if None in [a,b,c,d]:continue
  main.extend(((a,c),(b,d)));near.extend(((a,b),(c,d)))
 return main,near
def covariance(a,b,k=1):
 n=len(a)
 return ratio(n*sum(x*y for x,y in zip(a,b))-sum(a)*sum(b),U*n*n*k)
def stats(pairs,f):
 C,D,Z,w,Q=zip(*(angles(a,b,f) for a,b in pairs))
 n=len(pairs);t=sum(Q)
 both=Q.count(0);one=sum((a==0)!=(b==0) for a,b in pairs)
 means=[ratio(sum(x),n) for x in [C,D,Z,w]]
 products=[ratio(sum(a*b for a,b in zip(w,x)),n*U) for x in [C,D,Z]]
 conc=ratio(U*sum(v*v for v in Q),t*t) if t else 0
 E=[ratio(q*U,t) if t else 0 for q in Q]
 return [both,one,*means,*products,covariance(w,Z),conc],(Z,C,E)
def local(rec):
 _,row,f=rec
 p,q=vectors(row,f)
 if not p:return [0]*25,None
 a,u=stats(p,f);b,_=stats(q,f)
 return [len(p),int(f>0),0,*a,*b],u if len(p)==24 else None
def together(day):
 packed=[local(x) if x is not None else (None,None) for x in day]
 full=[u for v,u in packed if u is not None]
 total=[[sum(col) for col in zip(*seq)] for seq in zip(*full)]
 out=[]
 for fields,vec in packed:
  if fields is None:
   out.append(None);continue
  fields[2]=len(full)-1 if vec is not None else 0
  extras=[]
  if fields[2]>=9:
   k=fields[2]
   for j,(row,allrows) in enumerate(zip(vec,total)):
    peer=[x-y for x,y in zip(allrows,row)]
    if not j:level=ratio(sum(peer),k*24)
    extras.extend([covariance(row,peer,k),covariance(row,peer[12:]+peer[:12],k)])
   extras.append(level)
  else:extras=[0]*7
  a=fields+extras
  assert len(a)==32 and max(map(abs,a))<2**63
  out.append(a)
 return out
def one(cal,d):
 if d==BAD:return [[0]*32 if d in a else None for a in cal]
 return together([a.get(d) for a in cal])
def history(cal,dates):
 records=[one(cal,d) for d in dates]
 return [(np.array(list(a)),np.array([r[i] for r in records if r[i] is not None],dtype='<i8')) for i,a in enumerate(cal)]
def query(hs,s):
 a=np.zeros((len(s),len(hs),32),dtype='<i8')
 for i,(ds,z) in enumerate(hs):
  j=ds.searchsorted(s)-1;ok=j>=0
  a[ok,i]=z[j[ok]]
 return a
