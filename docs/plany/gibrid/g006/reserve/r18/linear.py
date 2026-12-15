"""Exact small linear algebra on canonical rationals; no data access."""
from fractions import Fraction as Q
from rational_sum import tree_sum,add


def dot(a,b):
    return tree_sum(x*y for x,y in zip(a,b))


def mean(values):
    values=list(values)
    if not values:raise ValueError('empty exact mean')
    return tree_sum(values)/len(values)


def solve(matrix,rhs):
    n=len(rhs)
    a=[list(map(Q,row))+[Q(b)] for row,b in zip(matrix,rhs)]
    if any(len(row)!=n+1 for row in a):raise ValueError('not square')
    for k in range(n):
        pivot=next((i for i in range(k,n) if a[i][k]),None)
        if pivot is None:raise ArithmeticError('singular exact system')
        a[k],a[pivot]=a[pivot],a[k]
        divisor=a[k][k]
        a[k]=[v/divisor for v in a[k]]
        for i in range(n):
            if i==k:continue
            f=a[i][k]
            if f:a[i]=[add(x,-f*y) for x,y in zip(a[i],a[k])]
    result=tuple(row[-1] for row in a)
    if any(dot(row,result)!=Q(b) for row,b in zip(matrix,rhs)):
        raise ArithmeticError('exact normal-equation residual')
    return result


def independent(gram):
    """Lexicographic independent columns of a positive semidefinite Gram."""
    selected=[]
    for j in range(len(gram)):
        if gram[j][j]<0:raise ArithmeticError('negative Gram diagonal')
        if not gram[j][j]:continue
        if not selected:
            selected.append(j);continue
        a=[[gram[i][k] for k in selected] for i in selected]
        c=[gram[i][j] for i in selected]
        schur=add(gram[j][j],-dot(c,solve(a,c)))
        if schur<0:raise ArithmeticError('Gram not PSD')
        if schur:selected.append(j)
    return tuple(selected)


def centered(design,response):
    if not design or len(design)!=len(response):raise ValueError('empty/misaligned fit')
    p=len(design[0])
    center=tuple(mean(r[j] for r in design) for j in range(p))
    target=mean(response)
    z=[tuple(add(x,-c) for x,c in zip(row,center)) for row in design]
    gram=[[dot([r[j] for r in z],[r[k] for r in z]) for k in range(p)] for j in range(p)]
    rhs=[dot([r[j] for r in z],[add(y,-target) for y in response]) for j in range(p)]
    return center,target,gram,rhs


def ridge(design,response,penalty=Q(22)):
    center,target,gram,rhs=centered(design,response)
    n=len(rhs)
    matrix=[[add(gram[i][j],penalty if i==j else Q(0)) for j in range(n)] for i in range(n)]
    coef=solve(matrix,rhs)
    return center,target,coef,gram,rhs,independent(gram)


def project(design,response):
    center,target,gram,rhs=centered(design,response)
    kept=independent(gram)
    result=[Q(0)]*len(rhs)
    if kept:
        c=solve([[gram[i][j] for j in kept] for i in kept],[rhs[i] for i in kept])
        for j,value in zip(kept,c):result[j]=value
    # Orthogonality to full original basis is exact even when dependent.
    if any(dot(row,result)!=b for row,b in zip(gram,rhs)):
        raise ArithmeticError('OLS projection orthogonality')
    return center,target,tuple(result),kept
