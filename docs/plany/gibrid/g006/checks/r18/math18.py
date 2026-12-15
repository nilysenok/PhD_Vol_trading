"""Independent exact small systems and balanced rational moments; no input reader."""
from fractions import Fraction as Q
from numeric import binary,logarithm

def total(values):
    v=list(values)
    while len(v)>1:v=[sum(v[j:j+2],Q(0))for j in range(0,len(v),2)]
    return v[0]if v else Q(0)

def dot(a,b):return total(x*y for x,y in zip(a,b))
def means(rows):return [total(c)/len(rows)for c in zip(*rows)]
def centered(rows,av):return [[a-b for a,b in zip(r,av)]for r in rows]
def gram(rows):return [[total(r[i]*r[j]for r in rows)for j in range(len(rows[0]))]for i in range(len(rows[0]))]

def solve(A,b):
    n=len(b);m=[list(map(Q,r))+[Q(v)]for r,v in zip(A,b)]
    for j in range(n):
        k=next((k for k in range(j,n)if m[k][j]),None)
        if k is None:raise ArithmeticError('singular exact system')
        m[j],m[k]=m[k],m[j];v=m[j][j];m[j]=[x/v for x in m[j]]
        for k in range(n):
            if k!=j:
                v=m[k][j];m[k]=[x-v*y for x,y in zip(m[k],m[j])]
    return [r[-1]for r in m]

def rank(A):
    a=[list(map(Q,r))for r in A];n=0
    if not a:return 0
    for j in range(len(a[0])):
        k=next((k for k in range(n,len(a))if a[k][j]),None)
        if k is None:continue
        a[n],a[k]=a[k],a[n];v=a[n][j];a[n]=[x/v for x in a[n]]
        for k in range(n+1,len(a)):
            v=a[k][j];a[k]=[x-v*y for x,y in zip(a[k],a[n])]
        n+=1
        if n==len(a):break
    return n

def log64(r):
    r=Q(r)
    if r==1:return Q(0)
    for p in (32,64,128,256,512,1024,2048):
        lo,hi=logarithm(r,p)
        if float(lo)==float(hi):return binary(float(lo))
    raise ArithmeticError('uncertified log rounding')

def ridge(G,rhs,ncol):
    A=[[G[i][j]+(22 if i==j else 0)for j in range(ncol)]for i in range(ncol)]
    beta=solve(A,rhs[:ncol])
    assert all(dot(r,beta)==y for r,y in zip(A,rhs))
    return tuple(beta)

def project(G,target=3):
    keep=[]
    for j in range(target):
        use=keep+[j]
        if rank([[G[i][k]for k in use]for i in use])>len(keep):keep=use
    gamma=[Q(0)]*target
    if keep:
        b=solve([[G[i][j]for j in keep]for i in keep],[G[i][target]for i in keep])
        for j,c in zip(keep,b):gamma[j]=c
    assert all(dot(G[i][:target],gamma)==G[i][target]for i in range(target))
    return tuple(gamma),len(keep)
