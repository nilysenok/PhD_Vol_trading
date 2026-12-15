"""K799. Simultaneous log-QLIKE fit with matched penalty controls."""
import numpy as np
from .queue746 import support
from .queue795 import V

SETS={'O':[0,1],'A':[0,1,2,3],'C':list(range(5)),'T':list(range(7)),
      'X':[0,1,2,3,7],'Yc':[0,1,2,3,7,8,9]}
PEN=('L','N','Dg','J')
ORDER=('A_J','C_J','T_J')
LABELS=tuple(k+'_'+t for k in SETS for t in PEN)


def transform(f):
    ok=(f[...,0]==1)&(f[...,3]>=9)
    z=np.zeros(ok.shape+(10,))
    _,q,r,m,A,B,C,T,D,_,c,t,d,_=f[ok].astype(float).T
    K=22**3
    G=np.sqrt(K*V)
    a=A/(22*m)
    M=m*(m-1)
    z[ok]=np.stack([q/22,r/G,a,B/(22**2*m)-a*a,C/(K*M),T/(m*G),D/(K*V*M),
                    c/(K*M),t/(m*G),d/(K*V*M)],axis=-1)
    assert np.max(abs(z),initial=0.)<=1+1.e-14
    return z,ok


def eligible(history,cut):
    info=support(history,cut)
    rows=np.zeros(17,int)
    if not info['n']:
        return dict(**info,active_names=0,varied=0),rows,None
    s,v,i,z,y=map(np.concatenate,zip(*history))
    rows=np.bincount(i,minlength=17)
    ids=np.flatnonzero(rows>=22)
    spread=np.zeros(z.shape[-1],bool)
    for j in ids:
        spread|=np.ptp(z[i==j],axis=0)>1.e-12
    info.update(active_names=len(ids),varied=spread.sum())
    if info['days']<22 or info['names']!=17 or len(ids)<9 or not spread.all():
        return info,rows,None
    x=np.zeros((len(ids),max(rows),z.shape[1]))
    a=np.zeros(x.shape[:2])
    center=np.zeros((len(ids),z.shape[1]))
    for k,j in enumerate(ids):
        mask=i==j
        center[k]=z[mask].mean(axis=0)
        x[k,:rows[j]]=z[mask]-center[k]
        a[k,:rows[j]]=y[mask]
    return info,rows,(ids,center,x,a)


def penalty(n,mode):
    return {'L':(22.,0.),'N':(44.,0.),'Dg':(44.-22./n,0.),'J':(44.,22./n)}[mode]


def predict(x,b):
    return np.einsum('itp,ip->it',x,b)


def residual(x,rho,b,mode):
    lam,c=penalty(len(b),mode)
    w=rho*np.exp(-predict(x,b))
    # Padded observations have zero design and zero ratio.
    grad=np.einsum('itp,it->ip',x,1-w)+lam*b-c*b.sum(0)
    mats=np.einsum('itp,itq->ipq',x*w[:,:,None],x)+lam*np.eye(b.shape[1])
    return grad,mats,w


def step(h,g,c):
    eye=np.eye(g.shape[1])
    inv=np.linalg.solve(h,np.broadcast_to(eye,h.shape))
    t=np.einsum('ipq,iq->ip',inv,g)
    if c:
        v=np.linalg.solve(eye-c*inv.sum(0),c*t.sum(0))
        t+=np.einsum('ipq,q->ip',inv,v)
    assert np.linalg.norm(np.einsum('ipq,iq->ip',h,t)-c*t.sum(0)-g)<=1.e-10*max(1,np.linalg.norm(g))
    return t


def solve(x,rho,mode):
    n,_,p=x.shape
    assert np.isfinite(rho).all() and (rho>=0).all()
    lam,c=penalty(n,mode)
    b=np.zeros((n,p))
    for _ in range(100):
        g,h,w=residual(x,rho,b,mode)
        err=np.linalg.norm(g)
        if err<=1.e-11:
            return b,err
        t=step(h,-g,c)
        v=predict(x,t)
        linear=(g*t).sum()
        assert linear<0
        quadratic=.5*(lam*(t*t).sum()-c*(t.sum(0)**2).sum())
        # Exact difference less linear term. No subtraction of large objectives.
        scale=1.
        for _ in range(100):
            u=-scale*v
            if u.max()<300:
                price=(w*(np.expm1(u)-u)).sum()+scale**2*quadratic
                if price<=-.75*linear*scale:
                    break
            scale*=.5
        else:
            raise ArithmeticError('step')
        b+=scale*t
    raise ArithmeticError('gradient')


def apply(state,rows,z,ok,xp,names):
    pred,actions,params={},{},[]
    for k,cols in SETS.items():
        if state is not None:
            ids,mu,x,rho=state
            design=np.ascontiguousarray(x[:,:,cols])
            test=(z[:,ids]-mu)[:,:,cols]
        for mode in PEN:
            rule=k+'_'+mode
            b=np.zeros_like(xp)
            norm=np.zeros(17)
            grad=0.
            if state is not None:
                beta,grad=solve(design,rho,mode)
                norm[ids]=np.linalg.norm(beta,axis=1)
                b[:,ids]=np.einsum('tip,ip->ti',test,beta)
                b[~ok]=0.
            for j,name in enumerate(names):
                params.append(dict(rule=rule,ticker=name,rows=rows[j],norm=norm[j],grad=grad))
            pred[rule]=xp*np.exp(b)
            assert np.isfinite(pred[rule]).all() and (pred[rule]>0).all()
            actions[rule]=b
    return pred,actions,params


def effects(y,xp,b):
    mask=y>0
    weights=np.broadcast_to(1./(17*mask.sum(0)),mask.shape)[mask]
    rho=y[mask]/xp[mask]
    v=b[mask]
    return dict(signal=(weights*rho*v).sum(),offset=-(weights*v).sum(),
                cost=(weights*rho*(np.expm1(-v)+v)).sum())
