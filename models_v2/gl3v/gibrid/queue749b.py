"""K752B. Decimal input and solves. Integer products with 32 decimal places."""
from decimal import Decimal as D, localcontext, getcontext
import numpy as np
from . import queue747 as c

SCALE=10**32
S=D(SCALE)
ZERO=D(0)
ONE=D(1)
HALF=D('0.5')


def helmert():
    q=np.full((17,16),ZERO,dtype=object)
    for k in range(1,17):
        t=ONE/D(k*(k+1)).sqrt()
        q[:k,k-1]=t
        q[k,k-1]=-k*t
    return q


def dd(x):
    return np.array([D.from_float(float(v)) for v in x.flat],object).reshape(x.shape)


def integer(x):
    return np.frompyfunc(lambda v:int((v*S).to_integral_value()),1,1)(x)


def decimal(x,scale=S):
    return np.frompyfunc(lambda v:D(int(v))/scale,1,1)(x)


def solve(a,b):
    # Positive definite normal equations. Include all right-hand sides at once.
    n=len(a)
    x=np.column_stack([a,b])
    for j in range(n):
        if x[j,j]<=ZERO:
            raise ValueError('singular')
        x[j,j:]=x[j,j:]/x[j,j]
        x[j+1:,j:]-=x[j+1:,j,None]*x[j,j:]
    for j in reversed(range(n)):
        x[:j,n:]-=x[:j,j,None]*x[j,n:]
    sol=x[:,n:]
    if b.ndim==1:
        sol=sol[:,0]
    if abs(a@sol-b).max()>D('1e-30'):
        raise ArithmeticError('normal equations')
    return sol


def designs(xp,base):
    assert getcontext().prec>=45
    u=dd(xp)
    v=dd(base)
    x=(u-v)/(u+v)
    q=helmert()
    count=len(x)
    first=np.broadcast_to(q,(count,17,16))
    two=np.stack([x,x*x],axis=-1)
    local=two-two.sum(1,keepdims=True)/D(17)
    m=np.arange(17)
    divisors=q[0]
    def moments(t):
        full=t.sum(1)
        return full[:,None]-t[:,c.I]-t[:,c.J],full
    a,b=moments(x)
    g,h=moments(x*x)
    l,r=moments(x**4)
    for j in range(3):
        if j==0:
            z,w=a/D(15),b/D(17)
        if j==1:
            z,w=g/D(15)-(a/D(15))**2,h/D(17)-(b/D(17))**2
        if j==2:
            z=np.full(a.shape,ZERO,dtype=object)
            w=np.full(b.shape,ZERO,dtype=object)
            nonzero=(x[:,c.REST]!=ZERO).any(2)
            z[nonzero]=l[nonzero]/(g[nonzero]**2)
            nonzero=(x!=ZERO).any(1)
            w[nonzero]=r[nonzero]/(h[nonzero]**2)
        graph=np.full((count,17,17),ZERO,dtype=object)
        edge=(w[:,None]-z)/D(17)
        graph[:,c.I,c.J]=edge
        graph[:,c.J,c.I]=edge
        graph[:,m,m]=-graph.sum(2)
        J=(graph.cumsum(2)[:,:,:16]-graph[:,:,1:]*np.arange(1,17,dtype=object))*divisors
        yield integer(np.concatenate([first,local,first*w[:,None,None],J],axis=2))


def dot(a,b):
    # Inputs have integer-valued object storage. No BLAS conversions.
    return a.T@b


class Moments:
    def __init__(self):
        self.gram=np.zeros((50,50),object)
        self.left=np.zeros(50,object)
        self.days=self.n=0
        self.names=np.zeros(17,bool)
        self.end=None

    def append(self,a,s,v,mask,end,xp=None,y=None):
        day,i=np.where(mask)
        if self.end is not None and self.end>=s.min():
            raise ValueError('order')
        if not ((s[day]<v[mask])&(v[mask]<=end)).all():
            raise ValueError('maturity')
        self.end=end
        self.names[i]=True
        self.days+=mask.any(1).sum()
        self.n+=len(i)
        x=a[mask]
        # w is rational with denominator dividing lcm(1,...,17).
        w=(12252240//mask.sum(1)[day]).astype(object)
        self.gram+=dot(x,x*w[:,None])
        if y is not None:
            b=integer(ONE-dd(y[mask])/dd(xp[mask]))
            self.left+=dot(x,w*b)

    def prepare(self,cut):
        if self.end is not None and self.end>=cut:
            raise ValueError('feedback')
        gram=decimal(self.gram,S*S*12252240)
        floating=gram.astype(float)
        rc=len(c.span(floating[:34,:34])[0])
        rt=len(c.span(floating)[0])
        info=dict(days=self.days,n=self.n,names=self.names.sum(),rank34=rc,rank50=rt)
        if not self.days:
            return dict(**info,sigma2=0.),False,None
        if rc!=34 or rt!=50:
            raise ValueError('rank')
        gamma=solve(gram[:34,:34],gram[:34,34:])
        norm=gram[34:,34:]-gram[34:,:34]@gamma
        variance=np.trace(norm)/D(16*int(self.days))
        active=self.days>=22 and self.names.all() and variance>D('1e-16')
        return dict(**info,sigma2=float(variance)),active,(gamma,norm,variance)

    def issue(self,a,prepared,ready,xp):
        if not ready:
            return np.zeros(17),dict(zero=len(a),cap=0),np.zeros((4,*xp.shape)),np.stack([xp]*4)
        gamma,norm,variance=prepared[2]
        sd=variance.sqrt()
        left=decimal(self.left,S*S*12252240)
        rhs=(left[34:]-gamma.T@left[:34])/sd
        theta=solve(norm/variance+np.eye(16,dtype=int).astype(object)*22,rhs)
        q=helmert()
        beta=q@theta
        params=np.stack([theta,q.T@np.roll(beta,1)],axis=1)
        vec=np.concatenate([-gamma@params,params],axis=0)/sd
        scores=decimal(a@integer(vec),S*S)
        length=np.frompyfunc(lambda t:t.sqrt(),1,1)((scores**2).sum(1))
        choose=np.minimum(length.min(1),HALF)
        choose[choose<=D('1e-12')]=ZERO
        length[length==ZERO]=ONE
        action=scores*(choose[:,None]/length)[:,None,:]
        b=np.moveaxis(action,2,0)
        b=np.concatenate([b,-b])
        assert abs(b.sum(2)).max()<D('1e-23') and abs(b).max()<=HALF+D('1e-35')
        np.testing.assert_allclose((b.astype(float)**2).sum(2),np.tile(choose.astype(float)**2,(4,1)),atol=2.e-15,rtol=0.)
        forecasts=dd(xp)[None,:,:]/(ONE+b)
        stat=dict(zero=(choose==ZERO).sum(),cap=(choose==HALF).sum())
        return beta.astype(float),stat,b.astype(float),forecasts.astype(float)
