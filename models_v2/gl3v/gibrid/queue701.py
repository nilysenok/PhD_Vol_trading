"""K704. Equal mean slope, different neighbor penalties."""
import io
from hashlib import sha256
from functools import lru_cache

import pandas as pd
import numpy as np
from . import queue699 as prior
from .queue699 import base,prev,CHANNELS,PARENTS,LIMIT,records,split,MODELS,controls,N,I,moments,P,mv,ROOT

OLD=dict(SL='VR',VL='VR',AL='VR',U='SR',K='SG',J='SE')
FILES=dict(coeff='4bfd2b2b25ac09c57f659a4d7524e5959a2ae686aff25f539dfb57c7ccc46a48',
           fit='9f171b43d4df2ecb924728ec430e37d2bf8a87dbdcd81162861614319cc495f7',
           ledger='86f3954434a9dcc4c1cd5f97ecf85a4dc95272a8db064ccd353ca89c8188a9c2')


@lru_cache(None)
def archive(name):
    raw=(ROOT/'early_699'/(name+'.csv')).read_bytes()
    if sha256(raw).hexdigest()!=FILES[name]:
        raise ValueError(name)
    return pd.read_csv(io.BytesIO(raw),dtype={'block':str},float_precision='round_trip')


def slope(x,y):
    if len(x)<126 or np.ptp(x)==0:
        raise ValueError('unsupported graph')
    z=x-x.mean()
    return z.dot(y-y.mean())/z.dot(z)


def profile(prefix,names,key,out):
    log={}
    phi=[]
    for name in names:
        one=prefix.loc[prefix.ticker==name]
        if one.date.duplicated().any() or not one.date.is_monotonic_increasing:
            raise ValueError('axis')
        x=one.set_index('date').rv.astype(float).copy()
        if name=='IRAO':
            x.loc[x.index==pd.Timestamp('2015-01-20')]=np.nan
        log[name]=np.log(x.where((x>0.)&np.isfinite(x)))
        y=log[name].to_numpy()
        take=np.isfinite(y[1:])&np.isfinite(y[:-1])
        phi.append((int(take.sum()),slope(y[:-1][take],y[1:][take])))
    panel=pd.DataFrame(log).dropna()
    market=[]
    for i,name in enumerate(names):
        x=panel.drop(columns=name).median(axis=1).to_numpy()
        market.append(slope(x,panel[name].to_numpy()))
        out['profiles'].append(dict(**key,ticker=name,nphi=phi[i][0],phi=phi[i][1],
                                     nmarket=len(panel),market=market[-1]))
    return np.array([a[1] for a in phi]),np.array(market)


def max_entropy(deg):
    v=np.log(deg)-.5*np.log(N-1)
    for _ in range(60):
        w=np.exp(v[:,None]+v[None,:])*(1.-I)
        d=w.sum(1)
        if abs(deg-d).max()<2.e-14:
            # A common set of node potentials implies every four-edge identity.
            log=np.log(w+I)
            residual=(log-v[:,None]-v[None,:])*(1.-I)
            if abs(residual).max()>1.e-11:
                raise ArithmeticError('entropy potentials')
            return w
        v+=np.linalg.solve(np.diag(d)+w,deg-d)
    raise ArithmeticError('entropy')


def lap(w):
    return np.diag(w.sum(1))-w


def graphs(phi,market):
    a=abs(phi[:,None]-phi)
    b=abs(market[:,None]-market)
    raw={}
    for k,dist in zip(CHANNELS,[a,b,a+b]):
        w=np.exp(-dist)*(1.-I)
        raw[k]=w*(N/w.sum())
    maps={}
    alt={'S':raw['V'],'V':raw['S'],'A':.5*(raw['S']+raw['V'])}
    for k,w in raw.items():
        maps[k+'R']=w
        maps[k+'G']=max_entropy(w.sum(1))
        maps[k+'E']=(1.-I)/(N-1)
        maps[k+'D']=np.roll(w,(1,1),(0,1))
        maps[k+'C']=alt[k]
        np.testing.assert_allclose(np.linalg.eigvalsh(lap(maps[k+'D'])),
                                   np.linalg.eigvalsh(lap(w)),atol=1.e-10,rtol=0.)
    for w in maps.values():
        np.testing.assert_array_equal(w,w.T)
        if abs(w.sum()-N)>1.e-10 or not ((w+I)>0.).all() or w.diagonal().any():
            raise ArithmeticError('weights')
    return maps


def solve(g,h,w):
    if not (h.diagonal()>0.).all():
        raise ValueError('zero curvature')
    b=g.sum()/(22.+h.sum())
    L=lap(w)
    eig=np.linalg.eigvalsh(L)
    m=np.einsum('ij,jk,kl->il',P,h,P)+22.*(I+L)
    d=np.linalg.solve(m,mv(P,g-b*h.sum(1)))
    grad=mv(P,mv(h,b+d)-g)+22.*(d+mv(L,d))
    err=abs(grad).max()/(1.+abs(g).max())
    energy=d.dot(mv(L,d))
    pair=.5*np.sum(w*(d[:,None]-d)**2)
    if not (abs(d.sum())<1.e-10 and err<=1.e-10 and abs(energy-pair)<1.e-10 and eig[1]>0.):
        raise ArithmeticError('fit')
    return b+d,dict(b0=b,norm=np.linalg.norm(d),energy=energy,low=eig[1],high=eig[-1],residual=err)


def subset(name,key):
    table=archive(name)
    return table[(table.branch==key['branch'])&(table.block==key['block'])]


def fit(w,r,s,key,names,out,prefix):
    old=subset('coeff',key)
    diag=subset('fit',key).set_index('rule')
    ref=prior.subset('moments',key)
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
        new[j]=(g,H)
    maps=graphs(*profile(prefix,names,key,out)) if len(s) else {}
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
        if len(s):
            W=maps[k]
            for i,l in zip(*np.triu_indices(N,1)):
                out['networks'].append(dict(**key,rule=k,i=names[i],j=names[l],w=W[i,l]))
            for j,h in enumerate(prev.H):
                b[:,j,0],rec=solve(*new[j],W)
                c[j,0]=rec['b0']
                err=max(err,rec['residual'])
                out['audit'].append(dict(**key,rule=k,h=h,**rec))
        result[k]=b,c,err
    return result


def actions(w,fits):
    out={}
    for rule in MODELS:
        beta=fits[rule][0]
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
            if dist<=1.e-12 or gap<=1.e-12:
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
