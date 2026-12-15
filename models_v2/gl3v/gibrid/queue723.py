"""K726. Additive loss comparisons on the exact K725 support."""
import numpy as np


def terms(y,f,g):
    if not (y.shape==f.shape==g.shape and y.ndim==2):
        raise ValueError('shape')
    if not all(np.isfinite(v).all() and (v>0).all() for v in (f,g)):
        raise ValueError('price')
    ok=y>0
    n=ok.sum(0)
    if n.min()==0 or np.isinf(y).any():
        raise ValueError('support')
    d=(g-f)/f
    common=np.where(ok,y,f)
    a=(f+g)/2
    z=f*(1+d)*np.divide(np.log1p(d),d,out=np.ones_like(d),where=d!=0)
    band=(z<common)&(common<a)&(f!=g)&ok
    med=np.array([np.median(col[valid]) for col,valid in zip(f.T,ok.T)])
    low=(f<=med)&ok
    p=(g-f)/(f*g)
    k=p*(common-a)
    j=p*(a-z)
    q=d/(1+d)*(common/f)-np.log1p(d)
    ef=np.where(ok,common-f,0.)
    eg=np.where(ok,common-g,0.)
    mae=abs(ef)-abs(eg)
    scale=np.sqrt((ef**2).sum(0)/n)+np.sqrt((eg**2).sum(0)/n)
    rmse=np.divide(2*(g-f)*(common-a),scale,where=scale!=0,out=np.zeros_like(f))
    np.testing.assert_allclose(q,k+j,rtol=1.e-12,atol=1.e-12)
    def profile(price):
        ratio=common/price
        m=np.where(ok,ratio,0.).sum(0)/n
        l=np.where(ok,np.log(ratio),0.).sum(0)/n
        return m,m-1-np.log(m),np.log(m)-l
    mf,df,sf=profile(f)
    mg,dg,sg=profile(g)
    gain=np.where(ok,q,0.).sum(0)/n
    level=df-dg
    np.testing.assert_allclose(gain-level,sf-sg,rtol=0,atol=1.e-11)
    arrays=dict(q=q,k=k,j=j,mae=mae,rmse=rmse)
    weighted={name:np.where(ok,v,0.)/(len(n)*n) for name,v in arrays.items()}
    info=dict(n=n,mf=mf,mg=mg,df=df,dg=dg,level=level,shape=gain-level)
    return weighted,info,dict(band=band.astype(int),low=low.astype(int))


def slices(y,f,g,names,s,t,v,outer):
    weighted,info,keys=terms(y,f,g)
    ok=y>0
    keys.update(all=np.full(ok.shape,'all'),
                ticker=np.broadcast_to(np.asarray(names),ok.shape))
    if outer:
        keys.update(month=np.broadcast_to(s.astype('datetime64[M]').astype(str)[:,None],ok.shape),
                    t=t,date=v.astype(str))
    rows=[]
    for axis,values in keys.items():
        labels=[0,1] if axis in ('band','low') else np.unique(values[ok])
        for key in labels:
            mask=ok&(values==key)
            rows.append(dict(axis=axis,key=str(key),n=mask.sum(),
                             **{a:w[mask].sum() for a,w in weighted.items()}))
    prof=[dict(ticker=name,**{k:v[i] for k,v in info.items()}) for i,name in enumerate(names)]
    return rows,prof
