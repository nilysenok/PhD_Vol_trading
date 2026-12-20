"""Convex tangent lower bounds, never retain a fitted hindsight forecast."""
import sys
import numpy as np
import pandas as pd
from . import inputs,joint,verify_fit
from .inputs import HERE,bank
from ..waves_1634 import screen


def tangent(X,r,w,budget,limit):
    # Orthonormal left coordinates stabilize rank-deficient indicators.
    from scipy.linalg import svd
    u,s,v=svd(X,full_matrices=False,check_finite=True)
    keep=s>s[0]*1e-11
    A=u[:,keep]
    a=np.zeros(A.shape[1])
    log_r=np.log(r)
    lower=0.
    upper=np.inf
    for _ in range(36):
        b=np.dot(a/s[keep],v[keep])
        f=np.dot(X,b)
        z=r*np.exp(-f)
        value=np.dot(w,z-1.-log_r+f)
        g=np.dot(w*(1.-z),X)
        cut=value-np.dot(g,b)-budget*np.linalg.norm(g)
        # Second path through q(ratio) and the minimum over a Euclidean ball.
        d=w*(1.-z)
        normal=np.einsum('n,nj->j',d,X)
        alt=np.sum(w*(z-np.log(z)-1)-d*f)-budget*np.sqrt(np.sum(normal**2))
        assert abs(alt-cut)<1e-8
        lower=max(lower,min(cut,alt))
        if np.linalg.norm(b)<=budget:
            upper=min(upper,value)
        if upper<limit-1e-10 or lower>limit+1e-9 or upper-lower<1e-9:
            break
        grad=np.dot(A.T,w*(1-z))
        step=np.linalg.solve(np.dot(A.T,(w*z)[:,None]*A),-grad)
        move=abs(np.dot(A,step)).max()
        a+=step*min(1.,2./max(move,1e-15))
    assert lower<=upper+1e-8
    return lower-limit,upper-limit


def radius(pack):
    b,x,y,v=pack
    r=np.where(y>0,y/b[...,None],1.)
    costs=[]
    for arm in (3,4):
        w=joint.weights(y,v,arm)
        np.testing.assert_allclose(w,verify_fit.weights(y,v,arm),atol=1e-13)
        costs.append((w*(r-1.-np.log(r))).sum())
    return float(np.ceil(np.sqrt(2*max(costs)))+1)


def run(write,stage=0):
    from . import extend,verify_extend
    suffix=str(stage) if stage else ""
    if stage:
        for name in ("EXTENSION.md","extend.py","verify_extend.py"):
            bank.ref.frozen(HERE/name)
        prev=HERE/("capacity"+(str(stage-1) if stage>1 else "")+".csv")
        bank.ref.frozen(prev)
        assert pd.read_csv(prev).can.min()==0
    for p in ('DESIGN.md','BOUNDS.md','limits.py','inputs.py','verify_path.py','joint.py',
              'verify_features.py','verify_fit.py','../waves_1634/SEAL.json','../waves_1634/DUE.json'):
        bank.ref.frozen((HERE/p).resolve())
    db,data=inputs.build()
    prices,personal=bank.score.controls(bank.source.OLD)
    screen.DATA=db,prices
    rows=[]
    radii={}
    for key,x in db.items():
        tag,block,h=key.split('_')
        k=tag+'_'+block
        if k not in radii:
            radii[k]=radius(inputs.training(data,k,0))
        cap=radii[k]
        B,X,Y,V=data[k][0]
        w,lim,bench,valid,_=screen.reference(x)
        assert np.array_equal(valid,Y[:,:,int(h)-1]>0)
        y=x['y']
        r=y[valid]/B[valid]
        rmse,mae=np.minimum(prices[key]['XP'],prices[key]['L_J'])[1:]
        for info in (0,1):
            t=X[:,:,:45+2*info]
            if stage:
                t=extend.extend(B,X,stage,info)
                c,z,_,_=data[k][1]
                np.testing.assert_allclose(t,verify_extend.extend(c,z,stage,info),rtol=1e-10,atol=1e-12)
            lo,hi=tangent(t[valid],r,w[valid],cap,bench)
            # Clip log interval to observed log r before exp to avoid overflow.
            size=cap*np.linalg.norm(t[valid],axis=1)
            best=B.copy()
            best[valid]*=np.exp(np.clip(np.log(r),-size,size))
            _,constraints=bank.score.metrics(y,best)
            assert (t[:,:,0]==1).all() and cap>0 and len(B)>=22
            ok=lo<=1e-9 and constraints['mae']<=mae+1e-13 and constraints['rmse']<=rmse+1e-13
            width=0
            if 'Q' not in block:
                for i in range(17):
                    ix=valid[:,i]
                    ll,_=tangent(t[ix,i],y[ix,i]/B[ix,i],w[ix,i]*17,cap,17*lim[i])
                    width+=int(ll<=1e-9)
            rows.append(dict(info=info,branch=tag,block=block,h=int(h),radius=cap,lower=lo,upper=hi,
                possible=int(ok),width=width,mae=constraints['mae']-mae,rmse=constraints['rmse']-rmse,
                event=int((X[:,:,7:10].sum(2)>0).sum()),mature=int(valid.sum()),
                received=int((X[:,:,10]>0).sum()),near=int((X[:,:,45]>0).sum()),issued=B.size))
    df=pd.DataFrame(rows)
    q=df.block.str.contains('Q')
    cols=['info','branch','h']
    qt=df[q].groupby(cols).possible.sum()
    tab=df[~q].set_index(cols).join(qt.rename('quarters')).reset_index()
    tab['can']=((tab.possible==1)&(tab.width>=9)&(tab.quarters>=np.where(tab.branch=='full',3,9))).astype(int)
    print(tab[cols+['lower','upper','width','quarters','can']].to_string(index=False))
    screen.save(HERE/f'limits{suffix}.csv',df,write)
    screen.save(HERE/f'capacity{suffix}.csv',tab,write)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('0','1','2','3') and sys.argv[2:] in ([],['--write'])
    run(bool(sys.argv[2:]),int(sys.argv[1]))
