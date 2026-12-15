"""Independent K17 model: exact rational systems after certified feature logs."""
from fractions import Fraction as Q
from dataclasses import dataclass
from numeric import binary, logarithm, difference


def log64(r):
    r=Q(r)
    if r==1:return Q(0)
    for precision in (32,64,128,256,512,1024,2048):
        lo,hi=logarithm(r,precision)
        if float(lo)==float(hi):return binary(float(lo))
    raise ArithmeticError('log binary64 rounding not certified')


def solve(A,b):
    """Independent exact Gaussian elimination; no BLAS or epsilon."""
    n=len(b);m=[list(map(Q,row))+[Q(v)] for row,v in zip(A,b)]
    for j in range(n):
        pivot=next((k for k in range(j,n) if m[k][j]),None)
        if pivot is None:raise ArithmeticError('singular exact system')
        m[j],m[pivot]=m[pivot],m[j]
        v=m[j][j];m[j]=[x/v for x in m[j]]
        for k in range(n):
            if k!=j:
                c=m[k][j];m[k]=[x-c*y for x,y in zip(m[k],m[j])]
    return [row[-1] for row in m]


def rank(A):
    m=[list(map(Q,row)) for row in A];r=0
    if not m:return 0
    for j in range(len(m[0])):
        k=next((i for i in range(r,len(m)) if m[i][j]),None)
        if k is None:continue
        m[r],m[k]=m[k],m[r];v=m[r][j];m[r]=[a/v for a in m[r]]
        for i in range(r+1,len(m)):
            v=m[i][j];m[i]=[a-v*b for a,b in zip(m[i],m[r])]
        r+=1
        if r==len(m):break
    return r


def dot(x,y):return sum((a*b for a,b in zip(x,y)),Q(0))
def means(rows):return [sum(c,Q(0))/len(rows) for c in zip(*rows)]
def centered(rows,avg):return [[a-b for a,b in zip(r,avg)]for r in rows]
def gram(rows):return [[sum((r[i]*r[j]for r in rows),Q(0))for j in range(len(rows[0]))]for i in range(len(rows[0]))]


def regress(rows,y,penalty):
    av=means(rows);yc=sum(y,Q(0))/len(y);v=centered(rows,av)
    G=gram(v);rhs=[sum((r[j]*(t-yc)for r,t in zip(v,y)),Q(0))for j in range(len(av))]
    A=[[a+(penalty if i==j else 0)for j,a in enumerate(row)]for i,row in enumerate(G)]
    beta=solve(A,rhs)
    assert all(dot(row,beta)==target for row,target in zip(A,rhs))
    return av,yc,beta,G


def features(B,XP,T,C):
    B,XP,T=map(binary,(B,XP,T))
    if min(B,XP,T,C)<=0:raise ValueError('positive source levels required')
    return [log64(B/C),log64(XP/B),log64(T/XP)]


@dataclass
class Fit:
    ready:bool
    n:int
    dates:int
    C:Q=Q(0)
    avg:tuple=()
    yc:Q=Q(0)
    beta0:tuple=()
    beta1:tuple=()
    gamma:tuple=()
    varb:Q=Q(0)
    rank0:int=0
    rank1:int=0
    projection_rank:int=0
    last_s:str=''
    last_tp:str=''


def fit(rows):
    dates=len({r['s']for r in rows});n=len(rows)
    if dates<22:return Fit(False,n,dates)
    C=sum((binary(r['B'])for r in rows),Q(0))/n
    v=[features(r['B'],r['XP'],r['T'],C)for r in rows]
    y=[binary(r['Y'])/binary(r['B'])for r in rows]
    av,yc,beta1,G=regress(v,y,Q(22))
    _,_,beta0,_=regress([r[:2]for r in v],y,Q(22))
    cv=centered(v,av);gx=gram([r[:2]for r in cv]);keep=[]
    for j in range(2):
        test=keep+[j];sub=[[gx[a][b]for b in test]for a in test]
        if rank(sub)>len(keep):keep.append(j)
    gamma=[Q(0),Q(0)]
    if keep:
        g=solve([[gx[a][b]for b in keep]for a in keep],
                [sum((r[j]*r[2]for r in cv),Q(0))for j in keep])
        for j,c in zip(keep,g):gamma[j]=c
    if G[2][2]==0:assert beta1[:2]==beta0 and beta1[2]==0
    return Fit(True,n,dates,C,tuple(av),yc,tuple(beta0),tuple(beta1),
               tuple(gamma),G[2][2]/n,rank(gx),rank(G),len(keep),
               max(r['s']for r in rows),max(r['tp']for r in rows))


def issue(fit,query):
    forbidden={'Y','tp','real','has_session'}
    if forbidden.intersection(query):raise ValueError('query contains future/label fields')
    B,XP,T=map(binary,(query['B'],query['XP'],query['T']))
    if min(B,XP,T)<=0:raise ValueError('nonpositive query forecast')
    mu=[float(B)]*3;z=[];eta=Q(0);bhat=None;b=None
    if fit.ready:
        v=features(float(B),float(XP),float(T),fit.C)
        b=v[2];x=[v[j]-fit.avg[j]for j in range(2)]
        bhat=fit.avg[2]+dot(x,fit.gamma);eta=b-bhat
        z0=fit.yc+dot(x,fit.beta0)
        z1=fit.yc+dot([*x,b-fit.avg[2]],fit.beta1)
        zE=fit.yc+dot([*x,bhat-fit.avg[2]],fit.beta1)
        assert z1-zE==fit.beta1[2]*eta
        if not query['ready_T']or fit.varb==0:z1=zE=z0
        z=[z0,z1,zE]
        mu=[float(B*max(Q(0),v))for v in z]
    S=[];C=[];codes=[]
    for m in mu:
        # Rational-plus-log comparison, not rounded feature-log substitution.
        take=fit.ready and difference(binary(m),XP,B).sign()>0
        S.append(float(XP if take else B));codes.append('XP'if take else'B')
        C.append(float(min(max(binary(m),min(B,XP)),max(B,XP)))if fit.ready else float(B))
    return dict(mu=mu,S=S,C=C,codes=codes,z=z,b=b,bhat=bhat,eta=eta,
                ready_meta=fit.ready,varb=fit.varb)
