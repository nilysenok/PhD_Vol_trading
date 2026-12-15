"""K697. Decompose the relative mean by nonnegative contributions."""
import numpy as np
from . import queue693 as base
from .queue693 import N,CHANNELS,controls,MODELS,split,PARENTS,LIMIT,prev

DIRECT={'U':'VR','K':'U','J':'SR'}


def parts(r,k):
    if (r<0).any() or not np.isfinite(r).all():
        raise ValueError('target')
    a=r.mean(1,keepdims=True)
    if k=='S':
        y=r*(np.maximum(0.,a-1.)/np.where(a>0.,a,1.))
    elif k=='V':
        y=np.maximum(0.,r-1.)
    else:
        y=np.maximum(0.,r-a)
    assert (y>=0.).all() and (y<=r).all()
    np.testing.assert_allclose((r-y)+y,r,rtol=1.e-12,atol=1.e-12)
    return r-y,y


def gate_features(w):
    means=w.mean(1)
    means[...,2]=means[...,3]
    means[...,3]=(w[...,2]**2).mean(1)
    return means


def gate(d,a,b,mode):
    if not len(d):
        return np.zeros(4),0.
    m=a+b
    if mode=='E':
        scale=m.sum()/(m>0.).sum()
        b=b/np.where(m>0.,m,1.)*scale
        m=(m>0.)*scale
    x=np.array([np.log(b.sum()/a.sum()) if mode=='R' else
                np.log(b.sum()/(m-b).sum()),0.,0.,0.])
    pen=np.array([0.,22.,22.,22.])
    def value(z):
        u=(d*z).sum(1)
        return (m*np.logaddexp(0.,u)-b*u).sum()+.5*(pen*z*z).sum()
    for j in range(81):
        u=(d*x).sum(1)
        p=np.exp(-np.logaddexp(0.,-u))
        g=(d*(m*p-b)[:,None]).sum(0)+pen*x
        if not j:
            den=1.+abs(g).max()
        err=abs(g).max()/den
        if err<=1.e-10:
            return x,err
        if j==80:
            break
        h=np.einsum('si,s,sj->ij',d,m*p*(1.-p),d,optimize=False)+np.diag(pen)
        step=np.linalg.solve(h,-g)
        f=value(x)
        slope=g.dot(step)
        if slope>=0.:
            raise ArithmeticError('direction')
        for q in range(41):
            alpha=2.**(-q)
            z=x+alpha*step
            if value(z)<=f+1.e-4*alpha*slope+1.e-13*(1.+abs(f)):
                x=z
                break
        else:
            raise ArithmeticError('line')
    raise ArithmeticError('iterations')


def statistics(key,k,r,names,out):
    total=r.mean(1).sum(0)
    rho=[]
    pieces=parts(r,k)
    for j,x in enumerate(pieces):
        a=x.mean(1)
        count=(a>0.).sum(0)
        if len(r) and count.min()<2:
            raise ValueError('low support')
        ratio=a.sum(0)/total if len(r) else np.full(3,.5)
        rho.append(ratio)
        for t,h in enumerate(prev.H):
            values=a[:,t]
            peak=values.max()/values.sum() if len(r) else None
            eff=values.sum()**2/np.square(values).sum() if len(r) else None
            for name,n in zip(names,(x[:,:,t]>0.).sum(0)):
                out['support'].append(dict(**key,channel=k,h=h,part=j,ticker=name,
                  npositive=n,ndates=count[t],peak=peak,effective=eff,rho=ratio[t]))
    np.testing.assert_allclose(rho[0]+rho[1],1.)
    return pieces,rho


def estimate(key,names,w,r,rule,part,out):
    w=base.prepare(w,rule)
    rows=[]
    for j,h in enumerate(prev.H):
        if len(w):
            b,c,e=base.solve(w[:,:,j],r[:,:,j],rule)
        else:
            b,c,e=np.zeros((N,4)),np.zeros(4),0.
        rows.append(b)
        for i,name in enumerate(names):
            out['coeff'].append(dict(**key,rule=rule,ticker=name,h=h,part=part,
                **dict(zip(['b0','bx','bz','bu','t0','tx','tz','tu'],[*b[i],*c]))))
        out['fit'].append(dict(**key,rule=rule,h=h,part=part,complete=len(r),residual=e))
    return np.stack(rows,axis=1)


def fit(key,names,w,r,out):
    d=gate_features(w)
    fits={}
    for k in CHANNELS:
        pieces,rho=statistics(key,k,r,names,out)
        a,b=[x.mean(1) for x in pieces]
        gatefit={}
        for mode in 'RE':
            values=[]
            for j,h in enumerate(prev.H):
                par,err=gate(d[:,j],a[:,j],b[:,j],mode)
                out['gate'].append(dict(**key,channel=k,h=h,mode=mode,
                  **dict(zip(['g0','g1','g2','g3'],par)),residual=err))
                values.append(par)
            gatefit[mode]=np.stack(values)
        origin={}
        for mode in 'RLEGDC':
            rule=k+mode
            fitkind='V'+(mode if mode in 'GDC' else 'R')
            rows=[]
            for j in range(2):
                start=len(out['coeff'])
                fitstart=len(out['fit'])
                if mode in 'LE':
                    rows.append(fits[k+'R'][0][j])
                    for field in ('coeff','fit'):
                        out[field].extend(dict(z) for z in origin[j][field])
                else:
                    rows.append(estimate(key,names,w,pieces[j]/rho[j],fitkind,j,out))
                if mode=='R':
                    origin[j]=dict(coeff=out['coeff'][start:],fit=out['fit'][fitstart:])
                for label in out['coeff'][start:]+out['fit'][fitstart:]:
                    label['rule']=rule
            fits[rule]=(rows,rho[1],gatefit['E' if mode=='E' else 'R'])
    for k,old in DIRECT.items():
        fitstart,start=len(out['fit']),len(out['coeff'])
        fits[k]=([estimate(key,names,w,r,old,0,out)],None,None)
        for label in out['coeff'][start:]+out['fit'][fitstart:]:
            label['rule']=k
    return fits


def log_shapes(w,fits):
    d=gate_features(w)
    out={}
    for rule in MODELS:
        coefficients,rho,gamma=fits[rule]
        x=base.prepare(w,rule) if rule.endswith('C') else w
        raw=[]
        for beta in coefficients:
            z=(x*beta).sum(-1)
            raw.append(z-z.mean(1,keepdims=True))
        if len(raw)==2:
            fraction=rho if rule.endswith('L') else np.exp(-np.logaddexp(0.,-(d*gamma).sum(-1)))[:,None,:]
            p,q=[np.exp(v)/np.exp(v).sum(1,keepdims=True) for v in raw]
            b=np.log((1.-fraction)*p+fraction*q)
            b-=b.mean(1,keepdims=True)
            cold=(raw[0]==0.).all(1,keepdims=True)&(raw[1]==0.).all(1,keepdims=True)
            b=np.where(cold,0.,b)
        else:
            b=raw[0]
        peak=abs(b).max((1,2),keepdims=True)
        scaled=b*(LIMIT/np.maximum(LIMIT,peak))
        for vec in (b,scaled):
            np.testing.assert_allclose(vec.sum(1),0.,atol=1.e-9)
        out[rule]=(b,scaled,np.broadcast_to(peak>LIMIT,b.shape))
    return out


def check_distances(key,w,fits,out):
    if not len(w):
        return
    a=log_shapes(w,fits)
    for k in CHANNELS:
        for j in controls(k):
            raw,dist=(abs(a[k+'R'][idx]-a[j][idx]).max() for idx in [0,1])
            if min(raw,dist)<=1.e-12:
                raise ValueError('indistinguishable')
            out['distance'].append(dict(**key,channel=k,control=j,raw=raw,maximum=dist))


def forecast(xp,t,fits):
    w=prev.features(xp,t)
    out={}
    for key,(_,a,cap) in log_shapes(w,fits).items():
        result=xp*np.exp(a)
        if (result<=0).any() or not np.isfinite(result).all():
            raise ArithmeticError('price')
        out[key]=(result,cap)
    return out
