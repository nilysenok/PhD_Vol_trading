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

BASE=list('WLRAH')
MEMLAB=['E5','E22','E63']
RULES=MEMLAB+BASE+['C'+b for b in BASE]
PAIRS=['L/W','A/R','R/W','A/L','A/W','A/H']
CONTRASTS=PAIRS+['C'+p.replace('/','/C') for p in PAIRS]
REQUIRED={'A1':('L/W','A/R'),'A2':('R/W','A/L'),'A3':('A/W','A/L','A/R','A/H')}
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

# The bounds in weight space are in units 1/D. Non-negative measures only.
BITS=320
DWEIGHT=1<<BITS

def normalize(q):
    n=len(q)
    peak=max(q)
    if peak<=0:raise ValueError('null')
    raw=[v*DWEIGHT/peak for v in q]
    low=[math.floor(v) for v in raw];high=[math.ceil(v) for v in raw]
    u=sum(high);l=sum(low)
    lo=[v*n*DWEIGHT//u for v in low]
    hi=[-(-v*n*DWEIGHT//l) for v in high]
    assert sum(lo)<=n*DWEIGHT<=sum(hi)
    return lo,hi

def factors(E):
    p=list(map(Q,E))
    l=1/p[1]**2
    r=sum((p[1]/b-p[1]/a)**2 for a,b in combinations(p,2))
    parts=tuple(((a-b)/(a*b))**2 for a,b in combinations(p,2))
    assert l*r==sum(parts)
    return l,r,l*r,parts

def precise(q):
    s=sum(q);assert s>0
    return [v*len(q)/s for v in q]

def measures(samples):
    n=len(samples)
    l,r,k,pp=zip(*(factors(row['E']) for row,y in samples))
    one=[Q(1)]*n
    absent=not any(k)
    inputs=dict(W=one,L=l,R=one if absent else r,A=one if absent else k)
    w={name:normalize(v) for name,v in inputs.items()}
    w['H']=w['W'] if absent else ([ (a+b)//2 for a,b in zip(w['L'][0],w['R'][0]) ],
                                 [ (a+b+1)//2 for a,b in zip(w['L'][1],w['R'][1]) ])
    @lru_cache(None)
    def exact(rule):
        if rule!='H':return precise(inputs[rule])
        if absent:return one
        return [(a+b)/2 for a,b in zip(exact('L'),exact('R'))]
    diff={}
    for pair in PAIRS:
        a,b=pair.split('/')
        if b=='H':
            different=any(x>v or y<u for x,y,u,v in zip(*w[a],*w[b]))
            if not different:different=exact(a)!=exact(b)
        else:
            va,vb=inputs[a],inputs[b]
            ref=next(i for i,v in enumerate(va) if v)
            different=not vb[ref] or any(x*vb[ref]!=y*va[ref] for x,y in zip(va,vb))
        diff['diff'+a+b]=int(different)
    no=set('RAH') if absent else set()
    return w,exact,diff,no,pp

def moments(U,lo,hi,scale,G,keep):
    n=len(U[0]); nD=n*scale
    assert sum(lo)<=nD<=sum(hi) and len(lo)==len(hi)==n
    sums=[dot(col,lo) for col in U]
    maxerr=max(y-x for x,y in zip(lo,hi))
    M=[max(map(abs,col)) for col in U]
    M2=n**3*maxerr*(3*scale+maxerr)
    out={}
    for j in keep:
        z=[x*w for w,x in zip(lo,U[j])]
        for k in keep+[22]:
            if k<j:continue
            val=n*nD*dot(z,U[k])-n*sums[j]*sums[k]+(22*scale**2*G[j] if j==k else 0)
            out[j,k]=val
            out[k,j]=val
    return out,sums,M2,M,maxerr

def stacking(U,pp,keep,gram,primary):
    # Independent row stack: original d² for 3n pairs, normalize total to n.
    n=len(pp);z=[v for part in zip(*pp) for v in part]
    a,b=normalize(z)
    lo=[x//3 for x in a];hi=[(y+2)//3 for y in b]
    D0=DWEIGHT
    assert sum(lo)<=n*D0<=sum(hi)
    cols=[u*3 for u in U]
    sums=[dot(x,lo) for x in cols]
    A,s,eps,M,e=primary
    err=3*max(y-x for x,y in zip(lo,hi))
    for j in keep+[22]:
        assert abs(sums[j]-s[j])<=n*(e+err)*M[j]
        if j==22:break
        wt=[v*x for v,x in zip(lo,cols[j])]
        for k in keep+[22]:
            if k<j:continue
            g=n*n*D0*dot(wt,cols[k])-n*sums[j]*sums[k]
            if j==k:g+=22*D0**2*gram[j]
            bound=(eps+n**3*err*(3*D0+err))*M[j]*M[k]
            assert abs(A[j,k]-g)<=bound
    return err

class Model:
    def __init__(self,fit,rule):
        self.fit=fit;self.rule=rule;self.exact=None
        lo,hi=fit.w[rule];self.lo=lo;self.hi=hi
        n=fit.n;den=DWEIGHT
        keep=self.keep=fit.keep
        p=moments(fit.U,lo,hi,den,fit.G,keep)
        A,s,eps,M,e=p
        self.stackerr=None
        if rule=='A' and not fit.no:self.stackerr=stacking(fit.U,fit.parts,keep,fit.G,p)
        self.s=s;self.A=A;self.err=e;self.M=M;self.eps=eps
        self.lower=min((22*den**2*fit.G[j] for j in keep),default=1)
        self.vec=gauss([[A[j,k] for k in keep] for j in keep],[A[j,22] for j in keep])
        residual=sum(abs(sum(A[j,k]*v for k,v in zip(keep,self.vec))-DEN*A[j,22]) for j in keep)
        weighted_max=M[22]*DEN+sum(M[k]*abs(v) for k,v in zip(keep,self.vec))
        self.res=residual+eps*weighted_max*sum(M[k] for k in keep)
        self.radius=-(-self.res//self.lower)
        self.mean_err=n*e*weighted_max
        # The fitted intercept is defined by the exact weighted means.
        # Independent check of centered sums on the approximate measure.
        assert abs(sum(lo)-n*den)<=n*e
        target=[y*DEN-sum(x[j]*v for j,v in zip(keep,self.vec)) for x,y in zip(zip(*fit.U),fit.U[-1])]
        numerator=s[-1]*DEN-sum(s[j]*v for j,v in zip(keep,self.vec))
        assert dot(lo,target)==numerator
        # Probe the normal equation for the intercept with independent
        # observation-wise products. Each E_i is in units U*D*n*DEN.
        row_errors=[v*den*n-numerator for v in target]
        rawerr=dot(lo,row_errors)
        self.intercept_error=abs(rawerr)
        self.intercept_bound=e*sum(map(abs,row_errors))+n*den*self.mean_err
        assert self.intercept_error<=self.intercept_bound
        if self.radius*10**14>DEN:self.fallback()

    def fallback(self):
        if self.exact is None:
            f=self.fit;w=f.exact(self.rule);assert sum(w)==f.n
            z=math.lcm(*(x.denominator for x in w))
            ww=[int(x*z) for x in w]
            A,s,_,_,_=moments(f.U,ww,ww,z,f.G,self.keep)
            b=bareiss([[A[j,k] for k in self.keep] for j in self.keep],[A[j,22] for j in self.keep])
            assert all(sum(A[j,k]*v for k,v in zip(self.keep,b))==A[j,22] for j in self.keep)
            self.exact=b,[Q(v,z*f.n*f.unit) for v in s]
        return self.exact

    def value(self,x):
        f=self.fit;n=f.n;d=n*DWEIGHT
        z=[x[j]*f.unit*d-self.s[j] for j in self.keep]
        center=self.s[-1]*DEN+sum(v*u for v,u in zip(z,self.vec))
        err=self.mean_err+self.radius*sum(abs(v)+n*self.err*self.M[j] for v,j in zip(z,self.keep))
        q=d*f.unit*DEN
        v=certified_round(Q(max(0,center-err),q),Q(max(0,center+err),q))
        if v is not None:return v,'bound'
        beta,means=self.fallback()
        m=means[-1]+sum((x[j]-means[j])*b for j,b in zip(self.keep,beta))
        return finite(max(0,m)),'exact'

    def export(self):
        scale=self.fit.n*DWEIGHT*self.fit.unit
        vec=(self.exact[0] if self.exact else [Q(y,DEN) for y in self.vec])
        theta=dict(zip(self.keep,vec))
        avg=[Q(v,scale) for v in self.s]
        r=dict(rule=self.rule,n=self.fit.n,intercept=finite(avg[-1]))
        for j in range(22):
            r['theta'+str(j)]=finite(theta.get(j,0))
            r['avg'+str(j)]=finite(avg[j])
            r['var'+str(j)]=finite(Q(self.fit.G[j],(self.fit.unit*self.fit.n)**2))
        cert=dict(rule=self.rule,keep=' '.join(map(str,self.keep)),grid=240,
                  unit=self.fit.unit,weight_grid=BITS,error=self.err,stack_error=self.stackerr,
                  coefficients=' '.join(map(str,self.vec)),res_l1=self.res,lower=self.lower,
                  radius=self.radius,exact=int(self.exact is not None),intercept_error=self.intercept_error,intercept_bound=self.intercept_bound)
        matrix=[dict(rule=self.rule,j=j,k=k,value=finite(Q(z,scale*scale)))
                for (j,k),z in self.A.items() if j<=k]
        return r,cert,matrix

class Fit:
    def __init__(self,samples):
        self.n=n=len(samples);self.samples=samples
        self.count={g:sum(row['g']==g for row,y in samples) for g in (-1,1)}
        self.no=set();self.diff={'diff'+p.replace('/',''):0 for p in PAIRS}
        self.models={}
        if n<22:return
        self.w,self.exact,self.diff,self.no,self.parts=measures(samples)
        C=list(zip(*(r['W']+(Q(y),) for r,y in samples)))
        self.unit=d=math.lcm(*(x.denominator for col in C for x in col))
        self.U=[[v.numerator*(d//v.denominator) for v in col] for col in C]
        self.G=[n*dot(col,col)-sum(col)**2 for col in self.U]
        self.keep=[j for j in range(22) if self.G[j]]
        for rule in BASE:self.models[rule]=Model(self,rule)
    def predict(self,row):
        E=row['E'];g=row['g']
        active=row['ok'] and self.n>=22 and self.count[g]>0
        reasons=['window']*bool(any(row['fb']))+['gzero']*(g==0)+['short']*(self.n<22)+['unseen']*(bool(g) and not self.count[g])
        f=dict(zip(MEMLAB,E));codes=dict(active=int(active),reason='|'.join(reasons),g=g,**self.diff)
        mu={};proof={}
        for rule in BASE:
            codes['active'+rule]=int(active and rule not in self.no)
            if active:
                v,method=self.models[rule].value(row['W'])
                code=choose(E,v)
                if rule in self.no:
                    assert (v,code)==(mu['W'],codes['W'])
                    method='kappa_zero'
            else:
                v=E[1];method='fallback';code=22
            mu[rule]=v;proof[rule]=method;codes[rule]=code
            f[rule]=E[MEM.index(code)]
            f['C'+rule]=max(v,min(E))
        return f,codes,mu,proof
