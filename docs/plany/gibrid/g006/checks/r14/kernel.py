"""Independent R14 rational features, certified logarithms and ridge solutions."""
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
import importlib.util, math
import numpy as np
import mpmath as mp
_spec=importlib.util.spec_from_file_location('r13_independent_exact',Path(__file__).parents[1]/'r13/exact.py')
ex=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(ex)
NAMES='AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
WIDTHS=(5,22,63)
MODELS=['W','P1','P2','P3','T1','T2','T3','H','H1','H2','H3']
RULES=['E5','E22','E63']+MODELS+['L'+r for r in MODELS]
PAIRS=[p for k in range(1,4) for p in [(f'P{k}','W'),(f'P{k}',f'T{k}'),('H',f'H{k}'),(f'LP{k}','LW'),(f'LP{k}',f'LT{k}'),('LH',f'LH{k}')]]
BREAK='2015-01-20'
sgn=lambda x:int(x>0)-int(x<0)

def unique_round(lo,hi):
    a,b=float(lo),float(hi)
    if not math.isfinite(a) or not math.isfinite(b):raise ArithmeticError('overflow')
    return a if a==b else None

@lru_cache(maxsize=200000)
def log_round(x):
    if x==1:return 0.
    for p in (48,96,192,384,768):
        a,b=ex.lg(x,p);v=unique_round(Q(a,10**p),Q(b,10**p))
        if v is not None:return v
    raise ArithmeticError('unresolved ln rounding')

@lru_cache(maxsize=200000)
def tau_round(f,g):
    if f==g:return float(f)
    den=1/g-1/f
    for p in (48,96,192,384,768):
        a,b=ex.lg(f/g,p);lo,hi=Q(a,10**p)/den,Q(b,10**p)/den
        if den<0:lo,hi=hi,lo
        v=unique_round(lo,hi)
        if v is not None:return v
    raise ArithmeticError('unresolved tau rounding')

def U(a,b):return Q(sum(sgn(x-y) for x in a for y in b),len(a)*len(b))
def state(r):
    assert len(r)>=63
    A,B,C=r[:5],r[5:22],r[22:63];a,b,c=[sum(v,Q())/len(v) for v in (A,B,C)];g=sgn(a-b)
    N,D=r[5:13],r[14:22];O=[r[j-1] for j in [*range(6,14),*range(15,23)] if j%2];T=[r[j-1] for j in [*range(6,14),*range(15,23)] if not j%2]
    mds=[g*((5*a-x)/4-b) for x in A]+[g*(a-(17*b-x)/16) for x in B]
    z=[sgn(g*U(A,B)),int(min(mds)<=0),sgn(g*(U(A,D)-U(A,N)))]
    t=[sgn(g*(sorted(A)[2]-sorted(B)[8])),int(max(mds)>=2*abs(a-b)),sgn(g*(U(A,O)-U(A,T)))]
    return dict(g=g,z=z,t=t,m=sgn(min(mds)),a=a,b=b,c=c,N=sum(N,Q())/8,D=sum(D,Q())/8,A=A,B=B)

def at(dates,values,name,s):
    j=int(np.searchsorted(dates,s,side='left'));ys=values[:j];ds=dates[:j]
    backs=[];E=[]
    for w in WIDTHS:
        reasons=[]
        if j<w:reasons.append('short')
        if name=='IRAO' and BREAK in ds[max(0,j-w):].tolist():reasons.append('break')
        q=math.fsum(float(x) for x in ys[-w:])/w if j>=w else 0.
        if j>=w and q<=0:reasons.append('nonpositive')
        if reasons:
            allv=[float(v) for d,v in zip(ds,ys) if not(name=='IRAO' and d==BREAK)]
            q=math.fsum(allv)/len(allv) if allv else 0.
            if q<=0:q=1e-4;reasons.append('prior')
        if not math.isfinite(q) or q<=0:raise ArithmeticError('invalid action')
        E.append(Q(q));backs.append('|'.join(reasons))
    out=dict(E=E,backs=backs,ok=not any(backs),g=0,z=[0]*3,t=[0]*3,W=None)
    if j<63:return out
    r=list(reversed(ys[-63:]));v=state(r);out.update(v)
    e=E;a,b,c=v['a'],v['b'],v['c'];A,B=v['A'],v['B']
    W=[Q(v['g']),a,b,c]+[Q(log_round(x)) for x in e]+[Q(tau_round(e[i],e[k])) for i,k in ((0,1),(0,2),(1,2))]
    W += [Q(sgn(-2*r[4]-r[3]+r[1]+2*r[0])),Q(sum(r[k]>r[k+11] for k in range(11))>=6),min(A),max(A),min(B),max(B),abs(a-b),v['N'],v['D'],v['N']-v['D'],sorted(A)[2],sorted(B)[8]]
    assert len(W)==22
    out['W']=W;out['ok']=out['ok'] and bool(v['g']);return out

def cols(rule):
    if rule=='W':return list(range(22))
    if rule[0]=='P':return list(range(22))+[22+2*(int(rule[1])-1)+j for j in (0,1)]
    if rule[0]=='T':return list(range(22))+[28+2*(int(rule[1])-1)+j for j in (0,1)]
    return list(range(22))+[22+2*k+j for k in range(3) if rule=='H' or k!=int(rule[1])-1 for j in (0,1)]

def design(rec,means,variation):
    row=list(rec['W']);g=rec['g']
    for typ in ('z','t'):
        for k in range(3):
            q=Q(rec[typ][k])-means[typ,k,g] if variation[typ,k,g] else Q()
            row += [q,g*q]
    return row

def exact_gram(rows):
    """Integer dot products after per-column common denominators; no rounded sums."""
    n=len(rows);p=len(rows[0]);ints=[];den=[];sums=[]
    for k in range(p):
        d=math.lcm(*(r[k].denominator for r in rows));col=[int(r[k]*d) for r in rows]
        den.append(d);ints.append(col);sums.append(sum(col))
    avg=[Q(sums[k],n*den[k]) for k in range(p)]
    gram=[[Q() for _ in range(p)] for _ in range(p)]
    for k in range(p):
        for l in range(k+1):
            v=Q(n*sum(x*y for x,y in zip(ints[k],ints[l]))-sums[k]*sums[l],n*den[k]*den[l]);gram[k][l]=gram[l][k]=v
    return avg,gram

def mq(x):return mp.mpf(x.numerator)/x.denominator

def solve_cert(gram,rhs):
    """Approximation plus exact residual / eigenvalue lower bound; cert radius rational."""
    if not rhs:return [],Q(),0
    low=22*min(gram[j][j][1] for j in range(len(rhs))) if False else None
    # gram already includes penalty; caller supplies lambda_min from 22*min(var).
    raise NotImplementedError

def fit(recs,ys):
    n=len(recs)
    if n<22:return dict(n=n,models={})
    means={};variation={};counts={}
    for typ in ('z','t'):
        for k in range(3):
            for g in (-1,1):
                v=[Q(r[typ][k]) for r in recs if r['g']==g];counts[g]=len(v)
                means[typ,k,g]=sum(v,Q())/len(v) if v else Q();variation[typ,k,g]=len(set(v))>=2
    rows=[design(r,means,variation) for r in recs];avg,gram=exact_gram(rows)
    ym=sum(ys,Q())/n;cy=[y-ym for y in ys]
    rhs=[sum((r[k]-avg[k])*y for r,y in zip(rows,cy)) for k in range(34)]
    models={}
    for rule in MODELS:
        full=cols(rule);use=[k for k in full if gram[k][k]>0]
        v=[gram[k][k]/n for k in use]
        A=[[gram[k][l]+(22*v[i] if i==j else 0) for j,l in enumerate(use)] for i,k in enumerate(use)]
        b=[rhs[k] for k in use];cert=None
        for precision in (80,160,320):
            with mp.workdps(precision):
                approx=mp.lu_solve(mp.matrix([[mq(x) for x in r] for r in A]),mp.matrix([mq(x) for x in b])) if use else []
                theta=[Q(str(x)) for x in approx]
            residual=[b[i]-sum((A[i][j]*theta[j] for j in range(len(use))),Q()) for i in range(len(use))]
            # L1 dominates Euclidean residual and maximum coefficient error.
            radius=sum(map(abs,residual),Q())/(22*min(v)) if use else Q()
            # The stronger precision is retained for near rounding boundaries on queries.
            cert=dict(theta=theta,radius=radius,precision=precision,residual=sum(map(abs,residual),Q()),use=use,avg=avg,ym=ym,A=A,b=b)
            if radius<Q(1,10**50):break
        models[rule]=cert
    return dict(n=n,models=models,means=means,variation=variation,counts=counts,gram=gram)

def predict(model,rec):
    fallback=not rec['ok'] or model['n']<22 or not model.get('counts',{}).get(rec['g'],0)
    levels={f'E{w}':e for w,e in zip(WIDTHS,rec['E'])};mu={};codes={};active=not fallback
    for rule in MODELS:
        if fallback:m=rec['E'][1];code=22;f=m
        else:
            cert=model['models'][rule];row=design(rec,model['means'],model['variation']);u=cert['use']
            dx=[row[k]-cert['avg'][k] for k in u]
            mid=cert['ym']+sum((x*t for x,t in zip(dx,cert['theta'])),Q())
            err=sum(map(abs,dx),Q())*cert['radius']
            m0=unique_round(max(Q(),mid-err),max(Q(),mid+err))
            if m0 is None:raise ArithmeticError('unresolved mu rounding; exact fallback required')
            m=Q(m0);vals=[ex.atom(m/e,e) for e in rec['E']];code=ex.best(vals);f=rec['E'][WIDTHS.index(code)]
        mu[rule]=m;codes[rule]=code;levels[rule]=f;levels['L'+rule]=m if fallback else max(m,min(rec['E']))
    return dict(levels=levels,mu=mu,codes=codes,active=active)
