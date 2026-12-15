"""Independent interval assembly permitted by R15A§21, no historical IO."""
from kernel import *
import kernel as exact

def point(x):x=asq(x);return (x,x)
def plus(a,b):return a[0]+b[0],a[1]+b[1]
def neg(a):return -a[1],-a[0]
def minus(a,b):return plus(a,neg(b))
def mul(a,b):
 v=[x*y for x in a for y in b];return min(v),max(v)
def divide(a,b):
 assert b[0]>0;return mul(a,(1/b[1],1/b[0]))
def center(a):return (a[0]+a[1])/2
def maximum(a):return max(abs(a[0]),abs(a[1]))
def total(values):
 lo=hi=Q()
 for a,b in values:lo+=a;hi+=b
 return lo,hi

class WeightIntervals:
 def __init__(self,raw,p,parts=None):
  self.raw=tuple(raw);self.p=p;self.parts=parts;self.scale=10**p;n=len(raw)
  if parts is not None:
   L,R=parts;self.lo=[(x+y)//2 for x,y in zip(L.lo,R.lo)];self.hi=[-(-(x+y)//2) for x,y in zip(L.hi,R.hi)]
   self.positive=[a or b for a,b in zip(L.positive,R.positive)]
  else:
   self.positive=[x>0 for x in raw];positions=[i for i,x in enumerate(raw) if x>0]
   if len(set(raw))==1:self.lo=self.hi=[self.scale]*n
   elif len(positions)==1:
    self.lo=self.hi=[n*self.scale if i==positions[0] else 0 for i in range(n)]
   else:
    bounds=[ex.encl(x,p) for x in raw];lo=sum(x for x,y in bounds);hi=sum(y for x,y in bounds)
    if lo<=0:raise ArithmeticError('normalization needs greater precision')
    self.lo=[n*self.scale*x//hi for x,y in bounds];self.hi=[-(-n*self.scale*y//lo) for x,y in bounds]
  self.intervals=[(Q(a,self.scale),Q(b,self.scale)) for a,b in zip(self.lo,self.hi)];self.actual=None
 def __len__(self):return len(self.raw)
 def __getitem__(self,k):return center(self.intervals[k])
 def __iter__(self):return (center(v) for v in self.intervals)
 def exact(self):
  if self.actual is None:
   if self.parts is None:self.actual=exact.normalized(self.raw)
   else:
    L,R=[x.exact() for x in self.parts];self.actual=Measure([l*R.den+r*L.den for l,r in zip(L.ints,R.ints)],2*L.den*R.den)
  return self.actual
 def __eq__(self,other):return same(self,other)

def same(a,b):
 if a is b:return True
 if any(x[1]<y[0] or y[1]<x[0] for x,y in zip(a.intervals,b.intervals)):return False
 if all(x[0]==x[1]==y[0]==y[1] for x,y in zip(a.intervals,b.intervals)):return True
 return exact.same_weights(a.exact(),b.exact())

def profile_weights(prices,p):
 q=[components(e) for e in prices];n=len(q);W=WeightIntervals([Q(1)]*n,p)
 out={'W':W,'L':WeightIntervals([r[0] for r in q],p)};reasons={r:'' for r in MODELS}
 if all(r[2]==0 for r in q):
  for r in ('R','A','H'):out[r]=W;reasons[r]='zero_kappa'
 else:
  out['R']=WeightIntervals([r[1] for r in q],p);out['A']=WeightIntervals([r[2] for r in q],p);out['H']=WeightIntervals([Q(1)]*n,p,(out['L'],out['R']))
 return out,reasons

def interval_system(X,Y,w):
 n=len(X);p=len(X[0]);avg,var=unweighted_statistics(X);keep=[j for j,v in enumerate(var) if v]
 # Integer column coordinates keep all outer sums small and rigorous.
 den=[math.lcm(*(r[j].denominator for r in X)) for j in range(p)];u=[[int(r[j]*den[j]) for r in X] for j in range(p)]
 dy=math.lcm(*(y.denominator for y in Y));yi=[int(y*dy) for y in Y];S=w.scale
 def moment(a,b=None,divisor=1):
  z=a if b is None else [x*y for x,y in zip(a,b)]
  lo=sum(x*(l if x>=0 else h) for x,l,h in zip(z,w.lo,w.hi));hi=sum(x*(h if x>=0 else l) for x,l,h in zip(z,w.lo,w.hi))
  return Q(lo,S*divisor),Q(hi,S*divisor)
 sx=[moment(col,divisor=d) for col,d in zip(u,den)];sy=moment(yi,divisor=dy)
 xbar=[mul(v,point(Q(1,n))) for v in sx];ybar=mul(sy,point(Q(1,n)))
 A=[];b=[]
 for j in keep:
  A.append([plus(minus(moment(u[j],u[k],den[j]*den[k]),mul(mul(sx[j],sx[k]),point(Q(1,n)))),point(22*var[j] if j==k else 0)) for k in keep])
  b.append(minus(moment(u[j],yi,den[j]*dy),mul(mul(sx[j],sy),point(Q(1,n)))))
 return dict(AI=A,bI=b,xbarI=xbar,ybarI=ybar,A=[[center(v) for v in r] for r in A],b=[center(v) for v in b],xbar=[center(v) for v in xbar],ybar=center(ybar),variance=var,keep=keep,n=n)

def interval_solve(sys,p):
 keep=sys['keep'];lower=22*min(sys['variance'][j] for j in keep) if keep else Q()
 with mp.workdps(110):
  candidate=mp.lu_solve(mp.matrix([[r14.mq(v) for v in r] for r in sys['A']]),mp.matrix([r14.mq(v) for v in sys['b']])) if keep else []
  theta=[Q(str(v)) for v in candidate]
 residual=[]
 for row,b in zip(sys['AI'],sys['bI']):residual.append(minus(total(mul(v,point(t)) for v,t in zip(row,theta)),b))
 bound=sum((maximum(v) for v in residual),Q());radius=bound/lower if keep else Q()
 if radius>=Q(1,10**40):raise ArithmeticError('system requires refinement')
 return dict(sys,theta=theta,radius=radius,residual=bound,precision=p,normalization_digits=p,lower=lower,mode='outward-normalized-moments-v1')

def fit(records,Y):
 n=len(records)
 if n<22:return dict(n=n,models={})
 X=[r['W'] for r in records];prices=[r['E'] for r in records];Y=list(map(Q,Y))
 for p in (128,256,512,1024):
  try:
   w,reasons=profile_weights(prices,p);models={}
   for rule in MODELS:
    equal=next((old for old in models if same(w[rule],w[old])),None)
    models[rule]=models[equal] if equal else interval_solve(interval_system(X,Y,w[rule]),p)
   return dict(n=n,models=models,weights=w,reasons=reasons,signs={r['g'] for r in records},differences={f+g:not same(w[f],w[g]) for f,g in PAIRS})
  except ArithmeticError:
   if p==1024:raise

def mean_rounded(model,x):
 if 'AI' not in model:return exact.mean_rounded(model,x)
 dx=[minus(point(x[j]),model['xbarI'][j]) for j in model['keep']]
 prediction=plus(model['ybarI'],total(mul(v,point(t)) for v,t in zip(dx,model['theta'])))
 error=sum((maximum(v) for v in dx),Q())*model['radius'];lo,hi=max(Q(),prediction[0]-error),max(Q(),prediction[1]+error)
 mu=r14.unique_round(lo,hi)
 if mu is None:raise ArithmeticError('unresolved query rounding; exact refinement required before admission')
 return Q(mu)

def predict(model,record):
 levels={f'E{w}':e for w,e in zip(WIDTHS,record['E'])};mu={};codes={};active={};fallback={}
 common=model['n']<22 or not record['ok'] or record['g'] not in model.get('signs',set())
 for rule in MODELS:
  if common:m=record['E'][1];code=22;f=m
  else:m=mean_rounded(model['models'][rule],record['W']);code=ex.best([ex.atom(m/e,e) for e in record['E']]);f=record['E'][WIDTHS.index(code)]
  reason='common' if common else model['reasons'][rule];active[rule]=not reason;fallback[rule]=reason;mu[rule]=m;codes[rule]=code;levels[rule]=f;levels['C'+rule]=m if common else max(m,min(record['E']))
 return dict(levels=levels,mu=mu,codes=codes,active=active,reasons=fallback,different={key:False for key in ('LW','AR','RW','AL','AW','AH')} if model['n']<22 else model['differences'])

def diagnostics(w,g):
 n=len(w);squares=total(mul(v,v) for v in w.intervals);ess=divide(point(n*n),squares)
 return dict(n=n,positive=sum(w.positive),max_share=Q(max(w.lo)+max(w.hi),2*n*w.scale),ess=center(ess),mass_neg=center(total(v for v,sg in zip(w.intervals,g) if sg<0)),mass_pos=center(total(v for v,sg in zip(w.intervals,g) if sg>0)))
