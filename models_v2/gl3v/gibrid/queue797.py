"""K800. Leave-one-out within-sign dispersion and squared mean."""
import numpy as np
from . import queue795 as ranks,queue796 as joint

PEN=joint.PEN
SETS={'Z':list(range(5)),'I':list(range(7)),'F':list(range(5))+[7,8],
      'M':list(range(9)),'G':list(range(11)),'R':list(range(9))+[13,14],
      'V':list(range(13)),'E':list(range(9))+[15,16,17,18]}
ORDER=('I_J','M_J','V_J')
LABELS=tuple(k+'_'+t for k in SETS for t in PEN)
effects=joint.effects


def summarize(u,ok):
    assert (u>=0).all() and (u<=1).all() and not u[~ok].any()
    k=ranks.rest(u>0)
    m=ranks.rest(ok)[:,:,None]
    S=ranks.rest(u)
    Q=ranks.rest(u*u)
    P=S*S/np.maximum(k*m,1)
    V=Q/np.maximum(m,1)-P
    assert (V>=-1.e-13).all()
    return [u.mean(-1),(S/np.maximum(m,1)).mean(-1),P.mean(-1),np.maximum(V,0.).mean(-1)]


def fields(x):
    ok=np.isfinite(x).all(-1)
    a=np.where(ok[:,:,None],x,0.)
    assert (a>=0).all()
    r=a[:,:,:1]
    d=a[:,:,1:]
    u=np.divide(r-d,r+d,out=np.zeros_like(d),where=(r+d)>0)
    pos,neg=(summarize(np.maximum(v,0.),ok) for v in (u,-u))
    return np.stack([t for pair in zip(pos,neg) for t in pair],axis=-1)


def query(dates,rv,s):
    ix=dates.searchsorted(s)[:,None]-np.arange(1,24)
    valid=ix[:,-1]>=0
    z=np.zeros((len(s),rv.shape[1],8))
    if valid.any():
        i=ix[valid]
        assert (dates[i[:,0]]<s[valid]).all()
        z[valid]=fields(np.rint(1.e12*rv[i].transpose(0,2,1)))
    return z


def augment(z):
    p,v=z[...,9:11],z[...,11:13]
    return np.concatenate([z,p+v,(p+v)/np.sqrt(2.),(p-v)/np.sqrt(2.)],axis=-1)


def eligible(old,start):
    info,rows,state=joint.eligible([(s,v,i,z[:,:10],y) for s,v,i,z,y in old],start)
    extra,rows2,ext=joint.eligible([(s,v,i,z[:,10:],y) for s,v,i,z,y in old],start)
    np.testing.assert_array_equal(rows,rows2)
    if state is None or ext is None:
        return info,rows,None,extra['varied']
    ids,mu,x,rho=state
    np.testing.assert_array_equal(ids,ext[0])
    expanded=augment(np.concatenate([mu[:,:5],ext[1]],axis=-1))
    design=augment(np.concatenate([x[:,:,:5],ext[2]],axis=-1))
    return info,rows,(ids,expanded,design,rho),extra['varied']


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
                beta,grad=joint.solve(design,rho,mode)
                norm[ids]=np.linalg.norm(beta,axis=1)
                b[:,ids]=np.einsum('tip,ip->ti',test,beta)
                b[~ok]=0.
            for j,name in enumerate(names):
                params.append(dict(rule=rule,ticker=name,rows=rows[j],norm=norm[j],grad=grad))
            pred[rule]=xp*np.exp(b)
            assert np.isfinite(pred[rule]).all() and (pred[rule]>0).all()
            actions[rule]=b
    for mode in PEN:
        a,b=pred['E_'+mode],pred['V_'+mode]
        assert (abs(a-b)<=1.e-11).all() and (abs(a-b)<=1.e-11*np.minimum(a,b)).all()
    return pred,actions,params
