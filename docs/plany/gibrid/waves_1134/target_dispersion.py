"""Synthetic preflight for revisions of a consensus about the same target."""
import numpy as np


def signals(near,far,live):
    # live[t] reports the presence of the instrument in the previous session.
    # No key or observation from the current evening enters the forecast.
    pos=np.full(live.shape,-1,int)
    for i,mask in enumerate(live.T):
        history=np.flatnonzero(mask)-1
        counts=np.cumsum(mask)
        ok=counts>=4
        pos[ok,i]=history[counts[ok]-4]
    valid=pos>=0
    before=np.take_along_axis(np.log(far),np.maximum(0,pos)[None],axis=1)
    after=np.log(near)
    def variance(x):
        x=x-x.mean(axis=0)
        return np.maximum(0.,((x*x).sum(axis=0)-25./24*x*x)/24)
    change=variance(after)-variance(before)
    news=variance(after-before)
    return np.where(valid,np.concatenate([change,news]),0.),valid


def alternative(near,far,live):
    out=np.zeros((50,*live.shape))
    mask=np.zeros_like(live)
    for i in range(live.shape[1]):
        history=[]
        for t,previous in enumerate(live[:,i]):
            if previous:
                history.append(t-1)
            if len(history)<4:
                continue
            mask[t,i]=True
            x=np.log(near[:,t,i])
            y=np.log(far[:,history[-4],i])
            for j in range(25):
                a=np.delete(x,j)
                b=np.delete(y,j)
                out[j,t,i]=np.var(a)-np.var(b)
                out[j+25,t,i]=np.var(a-b)
                cov=np.mean((b-b.mean())*((a-b)-(a-b).mean()))
                if abs(out[j,t,i]-out[j+25,t,i]-2*cov)>1e-11:
                    raise ArithmeticError('variance identity')
    return out,mask


def synthetic():
    rng=np.random.default_rng(1534)
    shape=(25,37,17)
    near,far=[np.exp(rng.normal(-8,.37,shape)) for _ in range(2)]
    live=rng.uniform(size=shape[1:])>.3
    live[0]=False
    live[:,0]=False
    live[1:,1]=True
    a,valid=signals(near,far,live)
    b,mask=alternative(near,far,live)
    assert np.array_equal(mask,valid)
    assert valid[:,1].sum()==33 and not valid[:,0].any()
    assert abs(a-b).max()<1e-12
    assert (a[25:]>=0).all() and (a[:,~valid]==0).all()
    for t in (1,4,9,23,36):
        n=near.copy()
        f=far.copy()
        l=live.copy()
        n[:,t:]*=2.3
        f[:,t-1:]*=.2
        l[t:]=~l[t:]
        np.testing.assert_array_equal(signals(n,f,l)[0][:,:t],a[:,:t])
    for change in (np.ones_like(near),np.full_like(near,10.)):
        c,_=signals(change,far*0+2,live)
        assert abs(c).max()<1e-12
    x=near.copy()
    x[10]*=7
    z,_=signals(x,far,live)
    assert abs(z[[10,35]]-a[[10,35]]).max()<1e-12
    print('PASS target dispersion synthetic only',valid.sum(),'aligned',abs(a-b).max())


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    synthetic()
