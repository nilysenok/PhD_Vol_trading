"""Quarterly descent on the final forecast, retaining the cash term."""
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug480_482 import design,warmup,source,run,K,apply

LIMIT = np.log(2.)


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_descent498.py'],check=True)


def weights(ids):
    _,index,counts = np.unique(ids,return_counts=True,return_inverse=True)
    return len(ids)/(len(counts)*counts[index])


def product(left,right):
    value = left @ right
    if not (np.isfinite(left).all() and np.isfinite(right).all() and np.isfinite(value).all()):
        raise FloatingPointError("Nonfinite matrix product")
    eq = {(1,1):'i,i->',(2,1):'ij,j->i',(2,2):'ij,jk->ik'}[left.ndim,right.ndim]
    direct = np.einsum(eq,left,right,optimize=False)
    scale = np.einsum(eq,abs(left),abs(right),optimize=False)
    if not np.isfinite(scale).all() or np.any(abs(direct-value)>4*left.shape[-1]*np.finfo(float).eps*scale):
        raise FloatingPointError("Matrix result beyond summation error bound")
    return value


def state(x,y,u,cash,w,b,a,k):
    t = product(x,b)
    arg = t.clip(-LIMIT,LIMIT)
    move = u*np.exp(arg)
    f = move+cash
    z = y/f
    q = (move/f)*(abs(t)<LIMIT)
    g = product(x.T,w*q*(1-z))+k*(b-a)
    h = product(x.T,(w*z*q*q)[:,None]*x)+k*np.eye(3)
    return arg,move/f,z,g,h


def change(w,z,l,b,a,step,k):
    # exp(-l)-1+l evaluated separately to avoid subtracting the first term.
    r = np.expm1(-l)+l
    m = abs(l)<1.e-4
    t = l[m]
    r[m] = t*t*(.5+t*(-1/6+t*(1/24-t/120)))
    return product(w,z*r+(1-z)*l)+product(k*step,b-a+.5*step)


def displacement(t,delta):
    lo,hi = -LIMIT-t,LIMIT-t
    offset = np.clip(delta,lo,hi)-np.clip(0.,lo,hi)
    # Crossing both bounds can lose a bit when subtracting translated limits.
    outside = abs(t)>LIMIT
    offset[outside] = (t[outside]+delta[outside]).clip(-LIMIT,LIMIT)-np.copysign(LIMIT,t[outside])
    return offset


def learn(x,y,u,cash,w,a,k,steps):
    b = a.copy()
    if not len(y):
        return b
    for _ in range(steps):
        arg,share,z,g,h = state(x,y,u,cash,w,b,a,k)
        d = np.linalg.solve(h,-g)
        if abs(d).max()<=1.e-8:
            break
        for j in range(17):
            step = d/(2**j)
            diff = displacement(product(x,b),product(x,step))
            l = np.log1p(share*np.expm1(diff))
            if change(w,z,l,b,a,step,k)<=product(.25*g,step):
                b = b+step
                break
        else:
            break
    return b


def coefficients(p,x,n):
    if n not in (498,499,500):
        raise ValueError(n)
    out = {k:np.zeros_like(x) for k in K}
    u = (p.C*p.M*(p.w*p.f_harj+(1-p.w)*p.L)).to_numpy()
    a = (x,p.rv.to_numpy(),u,(p.C*p.D).to_numpy())
    ids = pd.factorize(p.ticker)[0]
    for period,ix in p.groupby(p.date.dt.to_period('Q')).indices.items():
        past = np.flatnonzero(p.tp.to_numpy()<period.start_time.to_datetime64())
        if not len(past):
            continue
        v = tuple(col[past] for col in a)
        group = ids[past]
        common = learn(*v,weights(group),np.zeros(3),17,1 if n==498 else 6)
        for t in np.unique(ids[ix]):
            own = group==t
            sample = tuple(col[own] for col in v)
            target = ix[ids[ix]==t]
            for k in K:
                out[k][target] = learn(*sample,np.ones(own.sum()),common,k,6 if n==500 else 1)
    return out


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    x = design(p)[0]
    out = {}
    for k,b in coefficients(p,x,n).items():
        a = (x*b).sum(1).clip(-LIMIT,LIMIT)
        out[f'P{k}'] = p.assign(B=a,b1=b[:,0],b2=b[:,1],b3=b[:,2],
            x1=x[:,0],x2=x[:,1],x3=x[:,2],**{f'H{n}_P{k}':apply(p,a)})
    return out


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'спуск по QLIKE после full и 2019')
