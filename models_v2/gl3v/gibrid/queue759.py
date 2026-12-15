"""K762. Fixed calendar-free execution kernels. No estimated returns."""
from fractions import Fraction as F
from functools import lru_cache
import numpy as np
from mpmath import mp
from .queue742 import BROKEN

WIDTH=44
S=10**46
UNIT=10**12
FIELDS=('last','exit','O','I','N','S','V','E','H')


def window(d,y,axis,bad):
    out=np.full((len(axis),WIDTH,2),-1,dtype='<i8')
    idx=d.searchsorted(axis)
    totals=np.r_[0,np.cumsum(y,dtype=np.int64)]
    assert np.all(np.diff(totals)>=0)
    rows=np.flatnonzero(idx>=66)
    q=idx[rows,None]-1-np.arange(WIDTH)
    assert np.all(d[q]<axis[rows,None])
    b=totals[q]-totals[q-22]
    ok=b>0
    if bad and BROKEN in d:
        ok &= (d[q]<BROKEN)|(d[q-22]>BROKEN)
    out[rows]=np.where(ok[:,:,None],np.stack((b,y[q]),axis=-1),-1)
    return out


def even(p,q):
    a,b=divmod(p,q)
    return a+int(2*b>q or 2*b==q and a%2==1)


def w(j):
    return F(1,(j+1)*(j+2)) if j>=0 else F(0)


def kernel(m):
    return F(2,(m+1)*(m+2)*(m+3))


@lru_cache(None)
def smooth(k):
    z=F(2,23)
    return -22*z*w(k-1)+22*z*z*sum((1-z)**(j-2)*w(k-j) for j in range(2,k+1))


@lru_cache(None)
def linear(h):
    rows=[(w(k-23),w(k-1),smooth(k)) for k in range(h+1,h+45)]
    return tuple(tuple(round(v*S) for v in x) for x in zip(*rows))


def impulse(u,h):
    c=[0]*(h+WIDTH)
    for k,v in enumerate(u,h+1):
        if k>=23:
            c[k-23]+=v
        c[k-1]-=v
    return c


def exact(pairs,h):
    u=[F(22*y-f,22*y+f) if f>0 else F(0) for f,y in pairs]
    O,I,A=[sum(v*b for v,b in zip(u,col)) for col in
           zip(*[(w(k-23),w(k-1),smooth(k)) for k in range(h+1,h+45)])]
    c=impulse(u,h)
    V=sum(x*y*kernel(i+j) for i,x in enumerate(c) if x for j,y in enumerate(c) if y)
    return u[0],u[22-h],O,I,(O-I)**2,O**2+I**2,V,A*A,u[22-h]**2


# Evaluate a polynomial in base 2^512 and recover the middle coefficient
# of its square times the reversed moment polynomial. Signed coefficient
# magnitudes are bounded by 66^2 * 4*S^3 < 2^511, so carries cannot alias.
BASE=1<<512


def encode(values):
    value=0
    for v in values:
        value=(value<<512)+v
    return value


@lru_cache(None)
def packed(n):
    assert 4*n*n*S**3<BASE//2
    return encode(round(S*kernel(j)) for j in range(2*n-1))


def square(c):
    a=encode(reversed(c))
    # Negative lower coefficients can borrow one. Use the nearest integer.
    total=a*a*packed(len(c))
    pos=512*(2*len(c)-2)
    result=(total+(1<<(pos-1)))>>pos
    return (result+BASE//2)%BASE-BASE//2


def rounded(p,q):
    x=p*UNIT
    if abs(2*(x%q)-q)*10**15<=2*q:
        return None
    return even(x,q)


def compute(pairs,h):
    nums=[(22*y-f,22*y+f) if f>0 else (0,1) for f,y in pairs]
    u=[even(a*S,b) for a,b in nums]
    x,q=nums[0],nums[22-h]
    O,I,A=[sum(a*b for a,b in zip(col,u)) for col in linear(h)]
    N=(O-I)**2
    sep=O*O+I*I
    V=square(impulse(u,h))
    assert sep-2*O*I==N and V*S+S**4//10**35>=N
    p=[even(a*UNIT,b) for a,b in (x,q)]
    p.extend((rounded(O,S*S),rounded(I,S*S),rounded(N,S**4),
              rounded(sep,S**4),rounded(V,S**3),rounded(A*A,S**4),
              even(q[0]*q[0]*UNIT,q[1]*q[1])))
    if None in p:
        return [round(v*UNIT) for v in exact(pairs,h)]
    return p


def matrix(raw,h):
    b=np.array([compute(pairs,h) for pairs in raw.reshape(-1,WIDTH,2).tolist()],dtype='<i8')
    return b.reshape(*raw.shape[:2],9)


def project(cols,indices):
    G=mp.matrix(len(cols))
    scale=mp.mpf(UNIT)**4
    for i,x in enumerate(cols):
        for j,y in enumerate(cols[:i+1]):
            G[i,j]=G[j,i]=mp.mpf(sum(a*b for a,b in zip(x,y)))/scale
    def spectral(m):
        v,T=mp.eigsy(m)
        assert mp.norm(m*T-T*mp.diag(v),mp.inf)<mp.mpf('1e-35')*max(1,mp.norm(m,mp.inf))
        use=[j for j,a in enumerate(v) if a>v[len(v)-1]*mp.mpf('1e-18')]
        return v,T,use
    rank=len(spectral(G)[2])
    for j in indices:
        keep=[a for a in range(len(cols)) if a!=j]
        v,T,sel=spectral(mp.matrix([[G[a,b] for b in keep] for a in keep]))
        cross=T.T*mp.matrix([G[i,j] for i in keep])
        residual=G[j,j]-mp.fsum(cross[i]**2/v[i] for i in sel)
        assert len(sel)==rank or len(sel)+1==rank and residual>0
        rms=mp.sqrt(residual/len(cols[0])) if len(sel)<rank else 0
        yield rank,len(sel),float(rms)


def geometry(data):
    if not len(data):
        yield from [(0,0,0.)]*4
        return
    cols=[[UNIT**2]*len(data)]+[[a*UNIT for a in data[:,j].tolist()] for j in (0,1,8,7,4,5,6)]
    yield from project(cols,[5,6,7])
    pairs=[[a*a for a in data[:,j].tolist()] for j in (2,3)]
    yield from project(cols[:5]+pairs+[cols[5]],[7])
