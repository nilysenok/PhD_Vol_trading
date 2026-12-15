"""Rational span and checkable log dependencies, without prime factorization."""
from fractions import Fraction as F
from math import gcd
from numeric import mp, iv, interval, fraction, PRECISIONS, NumericalStop

def dot(a,b): return sum(x*y for x,y in zip(a,b))

def add(d,k,v):
    if k>1 and v:
        d[k]=d.get(k,F(0))+v
        if not d[k]: del d[k]

def log_zero(bases,coefficients):
    work={}
    for q,c in zip(bases,coefficients):
        add(work,q.numerator,F(c));add(work,q.denominator,-F(c))
    initial=dict(work);steps=[]
    while True:
        pair=None
        keys=sorted(work)
        for i,a in enumerate(keys):
            for b in keys[i+1:]:
                g=gcd(a,b)
                if g>1:
                    pair=(a,b,g);break
            if pair:break
        if not pair:break
        a,b,g=pair;ea,eb=work.pop(a),work.pop(b)
        add(work,g,ea+eb);add(work,a//g,ea);add(work,b//g,eb)
        steps.append([str(a),str(b),str(g)])
    return not work,{'initial':[[str(a),fraction(b)] for a,b in sorted(initial.items())],
                     'gcd_steps':steps,'coprime':[[str(a),fraction(b)] for a,b in sorted(work.items())]}

def rational_basis(columns):
    basis=[];pivots=[];kept=[]
    for j,c in enumerate(columns):
        v=list(c)
        for old in basis:
            scale=dot(v,old)/dot(old,old)
            v=[x-scale*y for x,y in zip(v,old)]
        pivot=next((i for i,x in enumerate(v) if x),None)
        if pivot is not None:
            basis.append(v);pivots.append(pivot);kept.append(j)
    return basis,pivots,kept

def build(B,X,mu,names,precision=96):
    assert len(B)==len(X)==len(mu)==len(names)==17
    active=[i for i,(b,x) in enumerate(zip(B,X)) if b!=x]
    q=[F.from_float(B[i])/F.from_float(X[i]) for i in active]
    rational=[]
    for i in active:
        b,x,m=map(F.from_float,(B[i],X[i],mu[i]));a=1/b-1/x
        rational.append([F(1),x-b,a,a*m])
    columns=list(map(list,zip(*rational))) if active else []
    basis,pivots,kept=rational_basis(columns)
    n=len(active)
    R=[[F(i==j)-sum(v[i]*v[j]/dot(v,v) for v in basis) for j in range(n)] for i in range(n)]
    proofs=[log_zero(q,row) for row in R]
    dependency=all(ok for ok,_ in proofs)
    mp.iv.dps=precision
    logs=[mp.iv.ln(iv(x)) for x in q]
    remainder=[mp.iv.mpf(0) if ok else sum((iv(c)*l for c,l in zip(row,logs)),mp.iv.mpf(0)) for row,(ok,_) in zip(R,proofs)]
    norm=sum((v*v for v in remainder),mp.iv.mpf(0))
    if dependency:norm=mp.iv.mpf(0)
    if not dependency and not norm.a>0: raise NumericalStop('log-rank unresolved')
    status='empty' if not active else 'exact_dependency' if dependency else 'positive_interval'
    proof={'active_indices':active,'rational_rank':len(basis),'rank':len(basis)+int(not dependency),
           'proof_status':status,'log_residual_norm':interval(norm),'precision':precision,
           'pivot_columns':kept,'pivot_rows':[names[active[i]] for i in pivots],
           'log_bases':[fraction(x) for x in q],
           'residual_coefficients':[[fraction(x) for x in row] for row in R],
           'dependency_witness':[p if zero else None for zero,p in proofs]}
    return proof,(basis,remainder,norm)

def verify(proof,B,X,mu,names):
    own,_=build(B,X,mu,names,proof['precision'])
    assert own==proof,'rank witness changed'
    return True

def project(z,active,internals):
    basis,remainder,norm=internals
    v=[z[i] for i in active]
    out=list(v)
    for b in basis:
        scale=sum((iv(x)*y for x,y in zip(b,v)),mp.iv.mpf(0))/iv(dot(b,b))
        out=[x-scale*iv(y) for x,y in zip(out,b)]
    if norm.a>0:
        scale=sum((x*y for x,y in zip(remainder,v)),mp.iv.mpf(0))/norm
        out=[x-scale*y for x,y in zip(out,remainder)]
    return out
