"""K702. Separate mean shrinkage from feedback of issuer contrasts."""
import io
from hashlib import sha256
from functools import lru_cache

import pandas as pd
import numpy as np
from .queue698 import base,prev,CHANNELS,PARENTS,LIMIT,records,split,MODELS,controls,N,I,moments
from .early_register552 import ROOT

P=I-1./N
REUSED={'U':'VR','K':'U'}
OLD={**{k+t:'S'+s for k in CHANNELS for t,s in zip('EGD','RGD')},'U':'U','K':'K','J':'J'}
FILES=dict(coeff='95762bf03bdafd62e2ac8ff6c87c8728bbd24a373478d60224f0bf3ef5baf6e4',
           moments='41cc368b907e6b1d3300bdb99d46adc744db819eb88c94ba5b31a01ed52c00af',
           fit='105db6a87323402f59028ab6e38a50e33d4153508e1fb3c9ad6fe43c9c7201ed',
           ledger='bd039d366ffb7baac4c87be1dd61e9ebe361efa16ed95a1b95cbacc0c0d16a97')


@lru_cache(None)
def archive(name):
    raw=(ROOT/'early_698'/(name+'.csv')).read_bytes()
    if sha256(raw).hexdigest()!=FILES[name]:
        raise ValueError(name)
    return pd.read_csv(io.BytesIO(raw),dtype={'block':str},float_precision='round_trip')


def mv(a,b):
    return np.einsum('ij,j->i',a,b)


def solve(g,h):
    if not np.isfinite(g).all() or not np.isfinite(h).all():
        raise ValueError('invalid')
    load=h.sum(1)
    b0=g.sum()/(22.+load.sum())
    bl=g.sum()/(22.*N/(N+1)+load.sum())
    joint=np.linalg.solve(h+22.*(P+1./N**2),g)
    m=np.einsum('ij,jk,kl->il',P,h,P)+22.*I
    u=mv(P,load)
    norm=np.linalg.norm(u)
    w=u/norm if norm>1.e-12 else u*0.
    dv,v=np.linalg.solve(m,np.column_stack([mv(P,g-b0*load),w])).T
    da=dv-v*(w.dot(dv)/w.dot(v)) if norm>1.e-12 else dv
    solution=dict(S=joint,V=b0+dv,A=b0+da)
    rows={}
    last=-np.inf
    for ch,x in solution.items():
        b=x.mean()
        d=x-b
        grad=mv(h,x)-g+22.*(d+b/N)
        val=.5*x.dot(mv(h,x))-g.dot(x)+11.*(d.dot(d)+b*b)
        if ch!='S':
            np.testing.assert_allclose(b,b0,atol=1.e-9,rtol=1.e-9)
            grad=mv(P,grad)
        if ch=='A':
            np.testing.assert_allclose(d.dot(load),0.,atol=1.e-9)
            grad=grad-w*w.dot(grad)
        err=abs(grad).max()/(1.+abs(g).max())
        if not (abs(d.sum())<1.e-9 and err<=1.e-10 and val>=last-1.e-9):
            raise ArithmeticError('solution')
        rows[ch]=dict(b=b,norm=np.linalg.norm(d),loading=d.dot(load),residual=err,Q=val,
                      b0=b0,bL=bl,unorm=norm,VA=np.linalg.norm(dv-da))
        last=val
    if not last<=-.5*b0*g.sum()+1.e-9:
        raise ArithmeticError('objective')
    return solution,rows


def subset(name,key):
    table=archive(name)
    return table[(table.branch==key['branch'])&(table.block==key['block'])]


def fit(w,r,s,key,names,out):
    old=subset('coeff',key)
    diag=subset('fit',key).set_index('rule')
    ref=subset('moments',key)
    z=w[:,:,:,2]
    center=z.mean(0) if len(s) else np.zeros((N,3))
    new={}
    for j,h in enumerate(prev.H):
        g,H=moments(r[:,:,j],z[:,:,j],s)['S']
        a=ref[(ref.channel=='S')&(ref.h==h)]
        if list(a.ticker)!=names:
            raise ValueError('tickers')
        np.testing.assert_allclose(a[['g']+['h'+str(i) for i in range(N)]].values,
                                   np.column_stack([g,H]),rtol=1.e-9,atol=1.e-9)
        x,rows=solve(g,H)
        for k,rec in rows.items():
            out['audit'].append(dict(**key,channel=k,h=h,**rec))
        new[j]=(x,rows)
    result={}
    for k in MODELS:
        if k in OLD:
            u=old[old.rule==OLD[k]]
            if list(u.ticker)!=np.repeat(names,3).tolist() or list(u.h)!=list(prev.H)*N:
                raise ValueError('layout')
            b=np.ascontiguousarray(u[['b0','bx','bz','bu']]).reshape(N,3,4)
            c=np.ascontiguousarray(u[['t0','tx','tz','tu']]).reshape(N,3,4)
            row=diag.loc[OLD[k]]
            assert row.complete==len(s) and row.residual<=1.e-10 and (c==c[:1]).all()
            result[k]=b,c[0],row.residual
            continue
        b=np.zeros((N,3,4))
        b[:,:,1]=center
        c=np.zeros((3,4))
        err=0.
        for j,(x,rows) in new.items():
            q=rows[k[0]]
            if k[-1]=='L':
                b[:,j,0]=c[j,0]=q['bL']
            else:
                b[:,j,0]=np.roll(x[k[0]],int(k[-1]=='C'))
                c[j,0]=q['b']
                err=max(err,q['residual'])
        result[k]=b,c,err
    return result


def actions(w,fits):
    out={}
    for rule in MODELS:
        beta=fits[rule][0]
        if rule in REUSED:
            b=(base.prepare(w,REUSED[rule])*beta).sum(-1)
        else:
            b=(w[:,:,:,2]-beta[:,:,1])*beta[:,:,0]
        b-=b.mean(axis=1,keepdims=True)
        peak=abs(b).max(axis=(1,2),keepdims=True)
        scaled=b*(LIMIT/np.maximum(LIMIT,peak))
        for x in (b,scaled):
            np.testing.assert_allclose(x.sum(1),0.,atol=1.e-9)
        out[rule]=(scaled,np.broadcast_to(peak>LIMIT,b.shape))
    return out


def check_distances(key,w,fits,out):
    if not len(w):
        return
    a=actions(w,fits)
    for i,k in enumerate(CHANNELS):
        for j in list(controls(k))+[v+'R' for v in CHANNELS[i+1:]]:
            dist=abs(a[k+'R'][0]-a[j][0]).max()
            gap=abs(fits[k+'R'][0][:,:,0]-fits[j][0][:,:,0]).max()
            if dist<=1.e-12 or (j not in REUSED and gap<=1.e-12):
                raise ValueError('indistinguishable')
            out['distance'].append(dict(**key,channel=k,control=j,maximum=dist))


def forecast(xp,t,fits):
    w=prev.features(xp,t)
    out={}
    for key,(a,cap) in actions(w,fits).items():
        result=xp*np.exp(a)
        if (result<=0).any() or not np.isfinite(result).all():
            raise ArithmeticError('price')
        out[key]=(result,cap)
    return out
