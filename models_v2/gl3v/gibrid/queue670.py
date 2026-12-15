"""K673. Fixed stakes and three simultaneous, outcome-free benchmarks."""
import numpy as np

RULES=('SR','VR','AR')
COLUMNS='KS KV KA US UV UA c D'.split()


def bridges(f,left,right,n):
    if any(x is None or x.shape!=f.shape or not (np.isfinite(x)&(x>0.)).all()
           for x in (f,left,right)):
        raise ValueError('incomplete curve')
    if n.shape!=f.shape or not np.isfinite(n).all():
        raise ValueError('personal scale')
    ok=n>0.
    local=np.where(ok,n,f)
    curve=np.where(ok,np.sqrt(left*right),f)
    peers=f.copy()
    repl=np.zeros_like(ok)
    ratios=np.where(ok,f/local,np.nan)
    for i in range(f.shape[1]):
        z=ratios[:,np.arange(f.shape[1])!=i]
        have=np.isfinite(z).sum(axis=1)>=8
        repl[:,i]=ok[:,i]&~have
        use=ok[:,i]&have
        if use.any():
            peers[use,i]=local[use,i]*np.nanmedian(z[use],axis=1)
    return np.stack((local,curve,peers),axis=-1),repl


def parts(y,f,g,T):
    valid=y>0.
    count=valid.sum(axis=0)
    if not count.min() or not np.isfinite(y[valid]).all():
        raise ValueError('labels')
    b=f/g-1.
    a=T/f[...,None]
    r=np.where(valid,y/f,1.)
    k=(1.-a)*b[...,None]
    u=(a-r[...,None])*b[...,None]
    c=b-np.log1p(b)
    d=np.log1p(b)-r*b
    w=valid/(len(count)*count)
    z=np.concatenate((k,u,c[...,None],d[...,None]),axis=2)*w[...,None]
    if not np.isfinite(z).all():
        raise ValueError('nonfinite')
    return z,valid&(b!=0.)


def bounds(u):
    block=u.sum(axis=(0,1))
    date=u.sum(axis=1)
    lo=[block.min(),date.min(axis=1).sum(),u.min(axis=2).sum()]
    hi=[block.max(),date.max(axis=1).sum(),u.max(axis=2).sum()]
    if min(np.diff([*lo[::-1],*hi])) < -1.e-11:
        raise ArithmeticError('not nested')
    return {f'{side}_{axis}':val for i,axis in enumerate(('all','day','row'))
            for side,val in [('lo',lo[i]),('hi',hi[i])]}


def summary(z,valid,changed,repl,mask):
    use=np.broadcast_to(mask,valid.shape)
    vals=np.where(use[...,None],z,0.)
    return dict(n=use.sum(),positive=(use&valid).sum(),changed=(use&changed).sum(),
                replace=(use&repl).sum(),**dict(zip(COLUMNS,vals.sum(axis=(0,1)))),
                **bounds(vals[:,:,3:6]))


def report(y,f,g,T,repl,groups):
    z,changed=parts(y,f,g,T)
    total=summary(z,y>0.,changed,repl,True)
    yield dict(axis='ALL',key='ALL',**total)
    for axis,keys in groups:
        rows=[dict(axis=axis,key=str(key),**summary(z,y>0.,changed,repl,keys==key))
              for key in np.unique(keys)]
        for col in ['n','positive','changed','replace']+COLUMNS:
            np.testing.assert_allclose(sum(r[col] for r in rows),total[col],atol=1.e-11,rtol=1.e-10)
        yield from rows
