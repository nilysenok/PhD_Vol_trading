"""K570. Fixed nuisance fit, three distinct profile estimators on mature rows."""
import numpy as np
from .spell566 import COLUMNS, X, T, W, OK
from .krug564_566 import normalize, fields, schur
from . import spell566


def root(gradient):
    if gradient(-1.)>=0.:
        return -1.
    if gradient(1.)<=0.:
        return 1.
    a,b = -1.,1.
    for _ in range(64):
        mid = (a+b)/2.
        if gradient(mid)>0.:
            b = mid
        else:
            a = mid
    return (a+b)/2.


def worst(g,h):
    """The maximising quadratic is found by comparing lines on each half-axis."""
    if g.min()<=0.<=g.max():
        return 0.
    sign = np.sign(g[0])
    def derivative(d):
        if sign*d<=0.:
            return -sign
        i = np.argmax(sign*(.5*h*d-g))
        return (22.+h[i])*d-g[i]
    return root(derivative)


def checked_sum(mask,x):
    """Keep the original BLAS values and check each using scalar accumulation."""
    if not np.isfinite(x).all():
        raise ArithmeticError('input to block sums')
    # Some BLAS kernels raise FP flags on even a finite masked sum (NUM567).
    with np.errstate(divide='ignore',invalid='ignore',over='ignore',under='ignore'):
        value = mask@x
    ref = np.einsum('ij,j->i',mask,x)
    bound = 8.*len(x)*np.finfo(float).eps*np.einsum('ij,j->i',mask,abs(x))
    if (not np.isfinite([value,ref,bound]).all() or (abs(value-ref)>bound).any()):
        raise ArithmeticError('block sums')
    return value


def remove(n,g,h):
    if n.sum()-max(n)<22:
        return 0.
    full = np.clip(g.sum()/(22.+h.sum()),-1.,1.)
    # Sum retained blocks directly. A large omitted outlier must cancel exactly.
    others = np.ones((len(n),len(n)))-np.eye(len(n))
    action = np.clip(checked_sum(others,g)/(22.+checked_sum(others,h)),-1.,1.)
    impact = abs(action-full)
    return action[np.flatnonzero(impact>=impact.max()-1.e-12)[0]]


def estimate(k,q,r,period):
    if not (np.isfinite(q).all() and np.isfinite(r).all() and (r>=0.).all()
            and len(q)==len(r)==len(period) and len(q)):
        raise ValueError('invalid fit')
    if k==63:
        def score(d):
            return np.sum(q*(1.-r*np.exp(-d*q)))+22.*d
        d = 0. if score(0.)==0. else root(score)
    else:
        _,idx,n = np.unique(period,return_inverse=True,return_counts=True)
        g = np.bincount(idx,weights=q*(r-1.))
        h = np.bincount(idx,weights=r*q*q)
        d = remove(n,g,h) if k==5 else worst(g*len(q)/n,h*len(q)/n)
    if not abs(d)<=1.:
        raise ArithmeticError('profile estimate')
    return 0. if abs(d)<=1.e-12 else d


def solve(lhs,x,w,z):
    rhs = np.einsum('ij,i->j',x,w*z)
    beta = np.linalg.solve(lhs,rhs)
    err = np.max(abs(np.einsum('ij,j->i',lhs,beta)-rhs))
    if not err<=1.e-9*max(1.,np.max(abs(rhs))):
        raise ArithmeticError('normal equations')
    return beta,err


def profile(g,k,w,z,level):
    x,pars = normalize(g[fields(k,'V',spell566)].to_numpy())
    lhs = schur.gram(x,w)+22.*np.eye(x.shape[1])
    theta,err = solve(lhs,x,w,z)
    t = np.einsum('ij,j->i',x,theta)
    v = g.B.to_numpy()*level*np.exp(2.*np.arcsinh(t))
    r = g.y.to_numpy()/v
    period = g.tp.dt.to_period('Q').astype('int64').to_numpy()
    fits = {(k,'V'):(pars,theta,err,0.)}
    for label,name in [('P',X[k]),('T',T[k])]:
        a,scales = normalize(g[[name]].to_numpy())
        gamma,res = solve(lhs,x,w,a[:,0])
        q = np.tanh(a[:,0]-np.einsum('ij,j->i',x,gamma))
        d = estimate(k,q,r,period)
        fits[k,label] = scales,np.r_[gamma,d],res,0.
    return fits


def forecast(g,s,k,label):
    pars,beta,_,_ = s[3][k,label]
    vpars,theta,_,_ = s[3][k,'V']
    x = normalize(g[fields(k,'V',spell566)].to_numpy(),vpars)[0]
    t = np.einsum('ij,j->i',x,theta)
    v = g.B.to_numpy()*(s[0]+s[1])*np.exp(2.*np.arcsinh(t))
    signal = normalize(g[[X[k] if label=='P' else T[k]]].to_numpy(),pars)[0][:,0]
    b = beta[-1]*np.tanh(signal-np.einsum('ij,j->i',x,beta[:-1]))
    f = v*np.exp(b)
    equiv = np.where(b==0.,t,np.sinh(np.arcsinh(t)+b/2))
    return f,int((abs(equiv)>=1.).sum()),float(max(abs(equiv)))
