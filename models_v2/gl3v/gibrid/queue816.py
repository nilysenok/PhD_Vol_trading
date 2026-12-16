"""K819. Dated first-stage offsets and three nested personal responses."""
import numpy as np
from . import queue815 as grid,queue796 as fit

WIDTH={'A':2,'O':7,'R':8,'T0':10}
PARENT={'U':'O','P':'T0','M':'R'}
MODES=('G','Dg','J','C')
LEVEL=tuple(WIDTH)+tuple(k+'_'+m for k in PARENT for m in MODES)
LABELS=LEVEL+tuple('Z'+k for k in LEVEL)
ORDER=tuple(k+'_J' for k in PARENT)+tuple('Z'+k+'_J' for k in PARENT)
RATIOS=('XP','O','T0','R')


def own(k):
    return 'Z'+PARENT[k[1]] if k.startswith('Z') else PARENT[k[0]]


def transform(hist,b,x):
    _,y,_,match=hist
    h=grid.boundary(b,x)
    count=match.sum(-1)
    ok=count>=9
    r=(x-b)/(x+b)
    g=y.reshape(*b.shape,4,5)
    z=(g-h[...,None,None])/(g+h[...,None,None])
    a=g.mean(-1)
    t=(a-h[...,None])/(a+h[...,None])
    w=z.mean(-1)
    j=t-w
    p=w[...,3]-w[...,:3].mean(-1)
    D=(z[...,0]-z[...,4])*(z[...,1]-z[...,3])/2
    L=grid.group(z)*8-D
    u=j[...,3]-j[...,:3].mean(-1)
    c=j[...,2]-j[...,[0,1,3]].mean(-1)
    def market(v):
        return np.einsum('tij,tj->ti',match,v)/np.maximum(count,1)
    m=market(p)
    features=np.stack([r,abs(r),*np.moveaxis(t,-1,0),j.mean(-1),p/2,L.sum(-1)/32,
                       abs(D).sum(-1)/32,u/2,c/2,D.sum(-1)/32,abs(D).sum(-1)/32,
                       m/2,market(abs(p))/2],axis=-1)
    signature=np.stack([u,(L+D).sum(-1)/32,m-p],axis=-1)
    np.testing.assert_allclose(signature[ok],grid.signals(hist,h,False)[ok],atol=1.e-13,rtol=0.)
    features[~ok]=0.
    assert np.isfinite(features).all() and (abs(features)<=1+1.e-13).all()
    return features,ok


def eligible(history,cut):
    info,rows,state=fit.eligible([(*v[:4],v[4][:,0]) for v in history],cut)
    counts=dict(u=0,p=0,m=0)
    if state is not None:
        ids,mu,x,_=state
        ratios=np.concatenate([v[4] for v in history])
        i=np.concatenate([v[2] for v in history])
        data=np.zeros(x.shape[:2]+(4,))
        for k,j in enumerate(ids):
            a=x[k,:rows[j]]
            data[k,:rows[j]]=ratios[i==j]
            for t,(key,parent) in enumerate(PARENT.items()):
                idx=10+2*t
                basis=a[:,[*range(WIDTH[parent]),idx+1]]
                y=a[:,idx]
                beta=np.linalg.lstsq(basis,y,rcond=1.e-12)[0]
                residual=y-np.einsum('ij,j->i',basis,beta)
                assert np.isfinite(residual).all()
                counts[key.lower()]+=int(np.linalg.norm(residual)>1.e-10)
        state=(ids,mu,x,data) if min(counts.values()) else None
    return dict(**info,**counts),rows,state


def pooled(x,y):
    # Optimize the mean of the per-name objectives plus the single ridge.
    v=x[:,:,0]
    t=0.
    for _ in range(100):
        w=y*np.exp(-v*t)
        g=(v*(1-w)).sum()/len(y)+22*t
        if abs(g)<=1.e-11:
            return np.full((len(y),1),t),abs(g)
        d=-g/((v*v*w).sum()/len(y)+22)
        scale=1.
        for _ in range(100):
            step=scale*d
            u=-v*step
            if u.max()<300 and (w*(np.expm1(u)-u)).sum()/len(y)+11*step**2<=-.75*g*step:
                break
            scale*=.5
        else:
            raise ArithmeticError('step')
        t+=step
    raise ArithmeticError('gradient')


def menu(b,x,f):
    h=grid.boundary(b,x)
    return np.where((x-b)*(f-h)<0,b,x)


def apply(state,rows,z,ok,b,xp,names):
    pred,params={},[]
    for name in LEVEL:
        base='XP' if name in WIDTH else own(name)
        f=xp if base=='XP' else pred[base]
        slope=np.zeros(17)
        norm=np.zeros(17)
        shift=np.zeros_like(f)
        grad=0.
        if state is not None:
            ids,mu,x,data=state
            if base=='XP':
                col=slice(WIDTH[name])
                mode='J'
            else:
                channel,mode=name.split('_')
                index=10+2*list(PARENT).index(channel)+int(mode=='C')
                col=slice(index,index+1)
                if mode=='C':
                    mode='J'
            design=np.ascontiguousarray(x[:,:,col])
            y=data[:,:,RATIOS.index(base)]
            beta,grad=pooled(design,y) if mode=='G' else fit.solve(design,y,mode)
            norm[ids]=np.linalg.norm(beta,axis=-1)
            if base!='XP':
                slope[ids]=beta[:,0]
            shift[:,ids]=np.einsum('tip,ip->ti',(z[:,ids]-mu)[:,:,col],beta)
            shift[~ok]=0.
        pred[name]=f*np.exp(shift)
        assert np.isfinite(pred[name]).all() and (pred[name]>0).all()
        for j,ticker in enumerate(names):
            params.append(dict(rule=name,ticker=ticker,rows=rows[j],norm=norm[j],grad=grad,slope=slope[j]))
    pred.update({'Z'+k:menu(b,xp,pred[k]) for k in LEVEL})
    return pred,params


def matured(y,mask,xp,issued):
    if issued is None:
        return np.zeros((int(mask.sum()),4))
    return np.stack([y[mask]/(xp if k=='XP' else issued[0][k])[mask] for k in RATIOS],axis=1)


def switches(y,b,x,old,new,delta):
    to_b=(new==b)&(old!=new)&(y>0)
    to_x=(new==x)&(old!=new)&(y>0)
    assert np.all((new==b)|(new==x))
    assert np.all((old==b)|(old==x))
    assert abs(delta.sum()-delta[to_b].sum()-delta[to_x].sum())<1.e-11
    return dict(toB=to_b.sum(),toX=to_x.sum(),gainB=delta[to_b].sum(),gainX=delta[to_x].sum())
