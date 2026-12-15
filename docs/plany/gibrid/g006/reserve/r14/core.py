"""Fixed per-block decisions on mature personal histories only."""
from datetime import date
from fractions import Fraction as Q
from itertools import combinations
from math import fsum
from exact import log_bounds,resolve

NAMES='AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
MEM=(5,22,63)
BRK=date(2015,1,20)


def quarter(d):
    return f'{d.year}Q{(d.month-1)//3+1}'


def blocks(end):
    for year in range(2015,end):
        for m in (1,4,7,10):
            cut=date(year,m,1)
            stop=date(year,m+3,1) if m<10 else date(year+1,1,1)
            yield quarter(cut),cut,stop
    yield str(end),date(end,1,1),date(end+1,1,1)


import math
from decimal import Decimal as D, localcontext
from functools import lru_cache,reduce
import hashlib

BASE=['W','P1','P2','P3','T1','T2','T3','H','H1','H2','H3']
MEMLAB=['E5','E22','E63']
RULES=MEMLAB+BASE+['L'+b for b in BASE]
PAIRS=['z1','z2','z3','t1','t2','t3']
CONTRASTS=[f'{p}{l}/{p}{r}' for k in '123' for p in ('','L')
           for l,r in [(f'P{k}','W'),(f'P{k}',f'T{k}'),('H','H'+k)]]
sign=lambda y:(y>0)-(y<0)
def finite(y):
    f=float(y)
    if not math.isfinite(f) or (y!=0 and f==0 and abs(y)>Q(1,2**1075)):
        raise ArithmeticError('float range error')
    return f if f else 0.

def sigint(r):
    """Integer common scale of RV over 63 lags."""
    a=[x.as_integer_ratio() for x in r]
    scale=max(d for _,d in a)
    return [v*(scale//d) for v,d in a],scale

def ev(k,j):
    return sum(sign(a-b) for a in k for b in j)

def states(rv):
    r,scale=sigint(rv)
    assert len(r)==63
    A,B,C=r[:5],r[5:22],r[22:]
    a,b,c=sum(A),sum(B),sum(C)
    gap=17*a-5*b
    g=sign(gap)
    N,F=B[:8],B[9:]
    O=B[1:8:2]+B[9::2]   # B[1] is lag 7, B[9] is lag 15
    E=B[:8:2]+B[10::2]
    assert len(O)==len(E)==8
    # Delete one point. Integer distances in units 1/(1360*scale).
    drop=[g*(17*(a-x)-4*b)*20 for x in A]+[g*(16*a-5*(b-x))*17 for x in B]
    ma,mb=sorted(A)[2],sorted(B)[8]
    z=(sign(g*ev(A,B)),int(min(drop)<=0),sign(g*(ev(A,F)-ev(A,N))),
       sign(g*(ma-mb)),int(max(drop)>=32*abs(gap)),sign(g*(ev(A,O)-ev(A,E))))
    first=[Q(g),Q(a,5*scale),Q(b,17*scale),Q(c,41*scale)]
    other=[sign(-2*A[4]-A[3]+A[1]+2*A[0]),int(sum(r[j]>r[j+11] for j in range(11))>=6),
           Q(min(A),scale),Q(max(A),scale),Q(min(B),scale),Q(max(B),scale),
           Q(abs(gap),85*scale),Q(sum(N),8*scale),Q(sum(F),8*scale),Q(sum(N)-sum(F),8*scale),
           Q(ma,scale),Q(mb,scale)]
    return first,other,z,sign(min(drop))

def certified_round(lo,hi):
    assert lo<=hi
    a,b=finite(lo),finite(hi)
    return a if a==b else None

@lru_cache(maxsize=180000)
def price_fn(a,b=None):
    if b is None and a==1:return Q(0),0
    if a==b:return a,0
    ratio=a if b is None else a/b
    multiplier=Q(1) if b is None else 1/(1/b-1/a)
    for p in [48,96,192,384,768,1536]:
        x,y=log_bounds(ratio,p)
        v=certified_round(*sorted((x*multiplier,y*multiplier)))
        if v is not None:return Q(v),p
    raise ArithmeticError('price unresolved')

def profile(name,t,past):
    E=[];fbs=[]
    for j in MEM:
        w=past[-j:]
        broken=name=='IRAO' and any(d==BRK for d,_,_ in w)
        x=fsum(r for _,_,r in w)/j if len(w)==j else 0.
        reasons=['short']*(len(w)<j)+['break']*broken+['zero']*(len(w)==j and x<=0)
        if reasons:
            prev=[r for d,_,r in past if name!='IRAO' or d!=BRK]
            x=fsum(prev)/len(prev) if prev else 0.
            if x<=0: x=1.e-4; reasons.append('prior')
        fbs.append('|'.join(reasons));E.append(x)
    assert all(x>0 and math.isfinite(x) for x in E)
    row=dict(date=t,u=past[-1][0] if past else None,E=E,fb=fbs,ok=False,g=None)
    if any(fbs):return row
    a,b,z,m=states([r for d,_,r in reversed(past[-63:])])
    g=int(a[0])
    row.update(g=g,z=z,m=m)
    if not g:return row
    vals=list(map(Q,E))
    cols=[price_fn(v) for v in vals]+[price_fn(x,y) for x,y in combinations(vals,2)]
    W=tuple(map(Q,a+[v for v,_ in cols]+b))
    assert len(W)==22
    row.update(W=W,ok=True,prec=tuple(p for _,p in cols))
    return row

def profiles(name,data):
    if any(r<0 or not math.isfinite(r) for _,_,r in data):raise ValueError('bad RV')
    if any(data[j-1][0]>=data[j][0] for j in range(1,len(data))):raise ValueError('bad order')
    return [profile(name,t,data[max(0,k-63):k] if k>=63 and name!='IRAO'
                    and all(x[2]>0 for x in data[k-63:k]) else data[:k]) for k,(t,_,_) in enumerate(data)]

def mature(name,data,rec,cut):
    samples=[];log=[]
    for row,(v,_,y) in zip(rec,data[22:]):
        if v>=cut:break
        state='break' if name=='IRAO' and v==BRK else 'ok' if row['ok'] else 'unavailable'
        if state=='ok': samples.append((row,y))
        log.append(dict(date=row['date'],tp=v,state=state))
    return samples,log

def choose(E,mu):
    best=0
    for j in (1,2):
        a,b=Q(E[j]),Q(E[best])
        if a==b:continue
        if resolve(Q(mu)*(1/a-1/b),[(a/b,1)])<0:best=j
    return MEM[best]

def features(rule):
    if rule=='W':return []
    if rule.startswith('H'):return [k for k in range(3) if str(k+1)!=rule[1:]]
    return [int(rule[1])-1+3*(rule[0]=='T')]

def columns(rule):
    return list(range(22))+[22+2*k+d for k in features(rule) for d in (0,1)]

def dot(x,y):
    return sum(map(int.__mul__,x,y))

def gauss(A,b):
    # Decimal is used only to propose the solution. Positive pivots are
    # guaranteed for the exact system. The certificate below is integral.
    n=len(A)
    with localcontext() as ctx:
        ctx.prec=94
        M=[list(map(D,r+[v])) for r,v in zip(A,b)]
        for j in range(n):
            p=M[j]
            if p[j]<=0:raise ArithmeticError('matrix lost precision')
            for i in range(j+1,n):
                row=M[i]
                if not row[j]:continue
                v=row[j]/p[j]
                for k in range(j+1,n+1):row[k]-=v*p[k]
        ans=[D(0)]*n
        for i in reversed(range(n)):
            r=M[i]
            ans[i]=(r[-1]-sum(r[j]*ans[j] for j in range(i+1,n)))/r[i]
        return [int((v*DEN).to_integral_value()) for v in ans]

DEN=1<<240
def bareiss(A,b):
    m=[r+[v] for r,v in zip(A,b)]
    n=len(A)
    prev=1
    for j in range(n):
        p=m[j]
        assert p[j]>0
        for i in range(j+1,n):
            r=m[i]
            for k in range(j+1,n+1):
                r[k],rem=divmod(r[k]*p[j]-p[k]*r[j],prev)
                assert not rem
        prev=p[j]
    x=[Q(0)]*n
    for i in reversed(range(n)):
        x[i]=Q(m[i][-1]-sum(x[j]*m[i][j] for j in range(i+1,n)),m[i][i])
    return x

class Solver:
    def __init__(self,A,b,floor):
        self.A=A;self.b=b
        self.exact=None
        if not A:
            self.vec=[];self.radius=0;self.res=0;self.lower=1
            return
        self.lower=floor
        try:self.vec=gauss(A,b)
        except ArithmeticError:
            self.vec=[0]*len(b)
            self.fallback()
        # ||u - uhat||_inf <= ||A uhat-b||_1 / lambda_min(A)
        self.res=sum(abs(dot(row,self.vec)-v*DEN) for row,v in zip(A,b))
        self.radius=(self.res+floor-1)//floor

    def fallback(self):
        if self.exact is None:
            self.exact=bareiss(self.A,self.b)
            assert all(sum(a*x for a,x in zip(row,self.exact))==b for row,b in zip(self.A,self.b))
        return self.exact

    def value(self,x,y0,nscale):
        mid=y0*DEN+dot(x,self.vec)
        err=self.radius*sum(map(abs,x))
        lo=Q(max(0,mid-err),nscale*DEN);hi=Q(max(0,mid+err),nscale*DEN)
        f=certified_round(lo,hi)
        if f is None:
            f=finite(max(0,(y0+sum(a*b for a,b in zip(x,self.fallback())))/nscale))
            return f,'exact'
        return f,'bound'

    def coef(self,j,factor):
        m=self.vec[j];r=self.radius
        lo=factor*Q(m-r,DEN)
        hi=factor*Q(m+r,DEN)
        v=certified_round(lo,hi)
        if v is None or (not v and r):
            return self.fallback()[j]*factor
        return Q(m,DEN)*factor

class Fit:
    def __init__(self,samples):
        n=self.n=len(samples)
        self.means={};self.var={};self.count={}
        self.models={}
        for g in (-1,1):
            rows=[r['z'] for r,y in samples if r['g']==g]
            self.count[g]=len(rows)
            self.means[g]=tuple(Q(sum(col),len(col)) for col in zip(*rows))
            self.var[g]=tuple(len(set(col))>1 for col in zip(*rows))
        if n<22:return
        matrix=[self.aug(r)+(Q(y),) for r,y in samples]
        data=[];self.sc=[];self.sm=[]
        for C in zip(*matrix):
            scale=math.lcm(*(e.denominator for e in C))
            x=[e.numerator*(scale//e.denominator) for e in C]
            total=sum(x)
            self.sc.append(scale);self.sm.append(total)
            data.append(x)
        assert len(data)==35
        gram=[[0]*35 for _ in range(35)]
        for i,v in enumerate(data):
            for j in range(i+1):
                gram[i][j]=gram[j][i]=n*dot(v,data[j])-self.sm[i]*self.sm[j]
        self.gram=gram
        self.valid=[gram[j][j]>0 for j in range(34)]
        self.varX=[Q(gram[j][j],n*n*self.sc[j]**2) for j in range(34)]
        self.avg=[Q(t,n*s) for t,s in zip(self.sm,self.sc)]
        for rule in BASE:
            keep=[j for j in columns(rule) if self.valid[j]]
            A=[[n*gram[j][k]+(22*gram[j][j] if j==k else 0) for k in keep] for j in keep]
            b=[n*gram[j][-1] for j in keep]
            low=min((22*gram[j][j] for j in keep),default=1)
            solver=Solver(A,b,low)
            self.models[rule]=(keep,solver)

    def aug(self,row):
        g=row['g']
        z=list(row['W'])
        for q,m,ok in zip(row['z'],self.means[g],self.var[g]):
            c=q-m if ok else Q(0)
            z.extend((c,g*c))
        return tuple(z)

    def coeff(self,rule):
        keep,solver=self.models[rule]
        return {k:solver.coef(j,Q(self.sc[k],self.sc[-1])) for j,k in enumerate(keep)}

    def slope(self,k,g):
        rule='P'+str(k)
        keep,solver=self.models[rule]
        ids=columns(rule)[-2:]
        val=Q(0);bound=Q(0)
        for j,s in zip(ids,[1,g]):
            if j in keep:
                i=keep.index(j)
                factor=Q(self.sc[j],self.sc[-1]*DEN)
                val+=s*factor*solver.vec[i]
                bound+=factor*solver.radius
        if not bound:return val
        if abs(val)>bound and certified_round(val-bound,val+bound) is not None:return val
        return sum((s*solver.fallback()[keep.index(j)]*Q(self.sc[j],self.sc[-1])
                    for j,s in zip(ids,[1,g]) if j in keep),Q(0))

    def params(self):
        result=[];certs=[]
        for rule,(keep,solver) in self.models.items():
            b=self.coeff(rule)
            row=dict(rule=rule,n=self.n,intercept=finite(self.avg[-1]))
            for i,j in enumerate(columns(rule)):
                row['theta'+str(i)]=finite(b.get(j,Q(0)))
                row['avg'+str(i)]=finite(self.avg[j])
                row['var'+str(i)]=finite(self.varX[j])
            result.append(row)
            certs.append(dict(rule=rule,keep=' '.join(map(str,keep)),grid=240,
                coefficients=' '.join(map(str,solver.vec)),res_l1=solver.res,lower=solver.lower,
                radius=solver.radius,exact=int(solver.exact is not None)))
        return result,certs

    def predict(self,row):
        E=row['E'];g=row['g']
        active=row['ok'] and self.n>=22 and self.count[g]>0
        reasons=['window']*bool(any(row['fb']))+['gzero']*(g==0)+['short']*(self.n<22)+['unseen']*(bool(g) and not self.count[g])
        f=dict(zip(MEMLAB,E));codes=dict(active=int(active),reason='|'.join(reasons),g=g)
        mu={};proof={}
        if active:
            X=self.aug(row)
            # If query denominators exceed the train LCM use a shared multiplier.
            xx=[self.n*x*scale-sm for x,scale,sm in zip(X,self.sc,self.sm)]
            extra=math.lcm(*(v.denominator for v in xx))
            vec=[v.numerator*(extra//v.denominator) for v in xx]
        for j,key in enumerate(PAIRS):
            codes[key]=row['z'][j] if 'z' in row else None
            codes['v'+key]=int(active and self.var[g][j])
        for rule in BASE:
            if active:
                keep,solver=self.models[rule]
                v,method=solver.value([vec[j] for j in keep],self.sm[-1]*extra,self.n*self.sc[-1]*extra)
                code=choose(E,v)
            else:
                v=E[1];method='fallback';code=22
            mu[rule]=v;proof[rule]=method;codes[rule]=code
            f[rule]=E[MEM.index(code)]
            f['L'+rule]=max(v,min(E))
        return f,codes,mu,proof
