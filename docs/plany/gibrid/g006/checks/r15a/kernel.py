"""Independent R15A mathematics; synthetic stage, no IO or author functions."""
from pathlib import Path
import importlib.util,sys,math
from fractions import Fraction as Q
import mpmath as mp
import numpy as np
_spec=importlib.util.spec_from_file_location('r14_independent',Path(__file__).parents[1]/'r14/kernel.py')
r14=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(r14)
NAMES=r14.NAMES;WIDTHS=r14.WIDTHS;MODELS=['W','L','R','A','H'];RULES=['E5','E22','E63']+MODELS+['C'+r for r in MODELS]
PAIRS=[('L','W'),('A','R'),('R','W'),('A','L'),('A','W'),('A','H')]
ALL_PAIRS=PAIRS+[("C"+f,"C"+g) for f,g in PAIRS]
REQUIRE={'A1':['L/W','A/R'],'A2':['R/W','A/L'],'A3':['A/W','A/L','A/R','A/H']}
at=r14.at;ex=r14.ex

class RationalView:
    """Exact numerator/denominator without costly eager gcd for export-only moments."""
    def __init__(self,n,d):
        assert d>0;self.numerator=n;self.denominator=d
    def as_fraction(self):return Q(self.numerator,self.denominator)
    def __float__(self):return self.numerator/self.denominator
    def __eq__(self,other):
        other=asq(other);return self.numerator*other.denominator==other.numerator*self.denominator
    def __add__(self,other):return self.as_fraction()+asq(other)
    __radd__=__add__
    def __sub__(self,other):return self.as_fraction()-asq(other)
    def __rsub__(self,other):return asq(other)-self.as_fraction()
    def __mul__(self,other):return self.as_fraction()*asq(other)
    __rmul__=__mul__
    def __truediv__(self,other):return self.as_fraction()/asq(other)

def asq(v):return v.as_fraction() if isinstance(v,RationalView) else Q(v)
def ratio(n,d):return RationalView(n,d) if d.bit_length()>4096 else Q(n,d)

def components(prices):
 e=list(map(Q,prices));assert len(e)==3 and min(e)>0
 L=1/e[1]**2;R=sum(((e[1]/e[k]-e[1]/e[j])**2 for j,k in ((0,1),(0,2),(1,2))),Q())
 kappa=sum(((1/e[k]-1/e[j])**2 for j,k in ((0,1),(0,2),(1,2))),Q())
 assert L*R==kappa;return L,R,kappa

class Measure(list):
    def __init__(self,numerators,denominator):
        self.ints=numerators;self.den=denominator
        super().__init__(RationalView(v,denominator) for v in numerators)
        assert sum(numerators)==len(numerators)*denominator

def normalized(values):
    v=list(map(Q,values));assert min(v)>=0 and any(v)
    common=math.lcm(*(x.denominator for x in v));z=[x.numerator*(common//x.denominator) for x in v];total=sum(z)
    return Measure([len(v)*x for x in z],total)

def same_weights(a,b):
    assert len(a)==len(b)
    if a is b:return True
    if isinstance(a,Measure) and isinstance(b,Measure):
        # Distinct correctly rounded values prove distinct normalized exact masses.
        if any(float(x)!=float(y) for x,y in zip(a,b)):return False
        return all(x*b.den==y*a.den for x,y in zip(a.ints,b.ints))
    a=list(map(asq,a));b=list(map(asq,b))
    ia=next((i for i,x in enumerate(a) if x),None);ib=next((i for i,x in enumerate(b) if x),None)
    if ia is None or ib is None:return ia==ib
    if not b[ia]:return False
    return all(x*b[ia]==y*a[ia] for x,y in zip(a,b))

def weights(prices):
    raw=[components(e) for e in prices];n=len(raw);assert n
    w={'W':Measure([1]*n,1),'L':normalized([x[0] for x in raw])};reason={r:'' for r in MODELS}
    if all(x[2]==0 for x in raw):
        for r in ('R','A','H'):w[r]=w['W'];reason[r]='zero_kappa'
    else:
        w['R']=normalized([x[1] for x in raw]);w['A']=normalized([x[2] for x in raw])
        L,R=w['L'],w['R'];w['H']=Measure([l*R.den+r*L.den for l,r in zip(L.ints,R.ints)],2*L.den*R.den)
    return w,reason

def unweighted_statistics(X):
 n=len(X);p=len(X[0]);mean=[sum((r[k] for r in X),Q())/n for k in range(p)]
 var=[sum(((r[k]-mean[k])**2 for r in X),Q())/n for k in range(p)]
 return mean,var

def system(X,Y,w):
    X=[list(map(Q,row)) for row in X];Y=list(map(Q,Y));n=len(X);p=len(X[0]);assert n==len(Y)==len(w)
    if not isinstance(w,Measure):w=list(map(Q,w));assert sum(w)==n
    den=[math.lcm(*(r[j].denominator for r in X)) for j in range(p)]
    u=[[int(r[j]*den[j]) for r in X] for j in range(p)];sums=[sum(c) for c in u]
    variance=[Q(n*sum(x*x for x in col)-ss*ss,n*n*d*d) for col,ss,d in zip(u,sums,den)]
    keep=[j for j,v in enumerate(variance) if v]
    dw=w.den if isinstance(w,Measure) else math.lcm(*(v.denominator for v in w));wi=w.ints if isinstance(w,Measure) else [int(x*dw) for x in w];dy=math.lcm(*(v.denominator for v in Y));yi=[int(v*dy) for v in Y]
    sx=[sum(v*x for v,x in zip(wi,col)) for col in u];sy=sum(v*y for v,y in zip(wi,yi))
    xbar=[ratio(v,n*dw*d) for v,d in zip(sx,den)];ybar=ratio(sy,n*dw*dy)
    A=[];b=[];AI=[];bi=[]
    gdiag=[n*sum(v*v for v in col)-ss*ss for col,ss in zip(u,sums)]
    for j in keep:
        line=[]
        for k in keep:
            moment=n*dw*sum(v*x*y for v,x,y in zip(wi,u[j],u[k]))-sx[j]*sx[k]
            line.append(n*moment+(22*dw*dw*gdiag[j] if j==k else 0))
        target=n*(n*dw*sum(v*x*y for v,x,y in zip(wi,u[j],yi))-sx[j]*sy)
        AI.append(line);bi.append(target)
        A.append([ratio(value,n*n*dw*dw*den[j]*den[k]) for k,value in zip(keep,line)])
        b.append(ratio(target,n*n*dw*dw*den[j]*dy))
    return dict(A=A,b=b,keep=keep,xbar=xbar,ybar=ybar,variance=variance,n=n,matrix_int=AI,rhs_int=bi,den=den,dy=dy,dw=dw,sx=sx,sy=sy,lower_int=22*dw*dw*min((gdiag[j] for j in keep),default=0))

def solve(sys):
    A,b,keep=sys['A'],sys['b'],sys['keep'];lower=22*min(sys['variance'][j] for j in keep) if keep else Q()
    for precision in (110,220,440):
        grid=int(precision*3);scale=2**grid
        with mp.workdps(precision):
            v=mp.lu_solve(mp.matrix(sys['matrix_int']),mp.matrix(sys['rhs_int'])) if keep else []
            coeff=[int(mp.nint(x*scale)) for x in v]
        res=[value*scale-sum(a*t for a,t in zip(row,coeff)) for row,value in zip(sys['matrix_int'],sys['rhs_int'])]
        rho=sum(map(abs,res));radius_int=-(-rho//sys['lower_int']) if keep else 0
        theta=[Q(sys['den'][j]*v,sys['dy']*scale) for j,v in zip(keep,coeff)]
        small=sum((Q(abs(r),sys['den'][j]) for j,r in zip(keep,res)),Q())
        raw_res=Q(small.numerator,small.denominator*scale*sys['n']**2*sys['dw']**2*sys['dy'])
        radius=raw_res/lower if keep else Q()
        if radius<Q(1,10**50):break
    else:raise ArithmeticError('refinement needed')
    return dict(sys,theta=theta,radius=radius,residual=raw_res,precision=precision,lower=lower,integer_coeff=coeff,integer_radius=radius_int,integer_residual=rho,scale=scale,grid=grid)

def fit(records,Y):
 n=len(records)
 if n<22:return dict(n=n,models={})
 X=[r['W'] for r in records];w,reasons=weights([r['E'] for r in records]);models={}
 for rule in MODELS:
  # Equal measures are literally one model, not separately approximated solutions.
  equal=next((old for old in models if same_weights(w[rule],w[old])),None)
  models[rule]=models[equal] if equal else solve(system(X,Y,w[rule]))
 return dict(n=n,models=models,weights=w,reasons=reasons,signs={r['g'] for r in records})

def exact_solution(A,b):
    n=len(b);a=[list(map(asq,row))+[asq(v)] for row,v in zip(A,b)]
    for k in range(n):
        pivot=next(i for i in range(k,n) if a[i][k]);a[k],a[pivot]=a[pivot],a[k]
        v=a[k][k];a[k]=[x/v for x in a[k]]
        for i in range(k+1,n):
            v=a[i][k]
            if v:a[i]=[x-v*y for x,y in zip(a[i],a[k])]
    result=[Q()]*n
    for k in reversed(range(n)):result[k]=a[k][-1]-sum((a[k][j]*result[j] for j in range(k+1,n)),Q())
    assert all(sum((asq(x)*t for x,t in zip(row,result)),Q())==asq(v) for row,v in zip(A,b))
    return result

def mean_rounded(model,x):
    if 'integer_coeff' in model:
        u=[model['n']*model['dw']*model['den'][j]*Q(x[j])-model['sx'][j] for j in model['keep']]
        e=math.lcm(*(v.denominator for v in u)) if u else 1;k=[int(v*e) for v in u]
        num=e*model['sy']*model['scale']+sum(v*t for v,t in zip(k,model['integer_coeff']))
        err=sum(map(abs,k))*model['integer_radius'];den=model['n']*model['dw']*e*model['dy']*model['scale']
        # Fraction.__float__ uses the same correctly rounded ratio, without needing gcd reduction.
        lo=float(Q(max(0,num-err),den,_normalize=False));hi=float(Q(max(0,num+err),den,_normalize=False));mu=lo if lo==hi else None
        dx=None
    else:
        dx=[Q(x[j])-model['xbar'][j] for j in model['keep']]
        mid=model['ybar']+sum((v*t for v,t in zip(dx,model['theta'])),Q());err=sum(map(abs,dx),Q())*model['radius']
        mu=r14.unique_round(max(Q(),mid-err),max(Q(),mid+err))
    if mu is None:
        if dx is None:dx=[Q(x[j])-asq(model['xbar'][j]) for j in model['keep']]
        if 'exact_theta' not in model:model['exact_theta']=exact_solution(model['A'],model['b'])
        exact=model['ybar']+sum((v*t for v,t in zip(dx,model['exact_theta'])),Q())
        mu=float(max(Q(),exact));model['exact_queries']=model.get('exact_queries',0)+1
    return Q(mu)

def predict(model,record):
 levels={f'E{w}':e for w,e in zip(WIDTHS,record['E'])};mu={};codes={};active={};fallback={}
 common=model['n']<22 or not record['ok'] or record['g'] not in model.get('signs',set())
 for rule in MODELS:
  if common:m=record['E'][1];code=22;f=m
  else:
   m=mean_rounded(model['models'][rule],record['W']);code=ex.best([ex.atom(m/e,e) for e in record['E']]);f=record['E'][WIDTHS.index(code)]
  reason='common' if common else model['reasons'][rule]
  active[rule]=not reason;fallback[rule]=reason;mu[rule]=m;codes[rule]=code;levels[rule]=f;levels['C'+rule]=m if common else max(m,min(record['E']))
 return dict(levels=levels,mu=mu,codes=codes,active=active,reasons=fallback,different={f+g:False if model['n']<22 else not same_weights(model['weights'][f],model['weights'][g]) for f,g in PAIRS})

def diagnostics(w,g):
    n=len(w)
    if isinstance(w,Measure):
        return dict(n=n,positive=sum(x>0 for x in w.ints),max_share=RationalView(max(w.ints),n*w.den),ess=RationalView(n*n*w.den*w.den,sum(x*x for x in w.ints)),mass_neg=RationalView(sum(x for x,v in zip(w.ints,g) if v<0),w.den),mass_pos=RationalView(sum(x for x,v in zip(w.ints,g) if v>0),w.den))
    return dict(n=n,positive=sum(x>0 for x in w),max_share=max(w)/n,ess=Q(n*n)/sum((x*x for x in w),Q()),mass_neg=sum((x for x,v in zip(w,g) if v<0),Q()),mass_pos=sum((x for x,v in zip(w,g) if v>0),Q()))

def transition_rank(e,f,g):
 ordered=sorted(set(e));return abs(ordered.index(f)-ordered.index(g))


def stacked_system(X,Y,prices):
    """Schur reduction of the 3-pair augmented objective; no division by three."""
    X=[list(map(Q,r)) for r in X];Y=list(map(Q,Y));p=len(X[0]);n=len(X)
    kap=sum((components(e)[2] for e in prices),Q())
    if not kap:return None
    factor=Q(n)/kap;G=[[Q() for _ in range(p+1)] for _ in range(p+1)];rhs=[Q()]*(p+1)
    for row,y,e in zip(X,Y,prices):
        for j,k in ((0,1),(0,2),(1,2)):
            d=1/Q(e[k])-1/Q(e[j]);a=[d]+[d*x for x in row];target=d*y
            for u in range(p+1):
                rhs[u]+=factor*a[u]*target
                for v in range(p+1):G[u][v]+=factor*a[u]*a[v]
    _,var=unweighted_statistics(X);keep=[j for j,v in enumerate(var) if v]
    for j in keep:G[j+1][j+1]+=22*var[j]
    assert G[0][0]==n
    A=[[G[j+1][k+1]-G[0][j+1]*G[0][k+1]/n for k in keep] for j in keep]
    b=[rhs[j+1]-G[0][j+1]*rhs[0]/n for j in keep]
    return A,b
