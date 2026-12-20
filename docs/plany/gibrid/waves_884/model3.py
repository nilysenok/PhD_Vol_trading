"""984–1033. Prefix sufficient statistics over already resolved forecasts."""
import numpy as np


def avg(q):
    return q.mean(1,keepdims=True)


def profile(q):
    return q+np.log(avg(np.exp(-q)))


def level(q):
    return -np.log(avg(np.exp(-q)))


def sigmoid(t):
    return 1/(1+np.exp(-np.clip(t,-40,40)))


def issue(x,s,h,history):
    if history:
        raise ValueError('This protocol restarts at each cut')
    index=x['origin']
    present=index>=0
    if np.any(index>=np.arange(len(s))[:,None]) or not np.array_equal(present,x['seen']>0):
        raise ValueError('Feedback chronology')
    rows=index.clip(min=0)
    names=np.arange(17)
    f=x['L_J']
    y=x['seen']
    r=y/f[rows,names]
    X=x['XP']
    a=np.log(X/f)
    m=avg(a)
    b=a-m
    l=np.log(f)
    k=l-avg(l)
    p=np.log(x['S841']/x['K841'])
    n=np.log(x['S839']/x['K839'])
    g=np.stack([np.log(x[t]/f) for t in 'XP C_J D R F835 V837 N838 S839 S840 S841'.split()])
    c,v=g.mean(0),g.std(0)
    d=np.diff(l,axis=0,prepend=l[:1])
    u=x['boundary']
    ones=np.ones_like(f)

    def estimate(*args,mode='sum'):
        z=np.stack([np.broadcast_to(z,f.shape) for z in args],axis=-1)
        old=z[rows,names]
        size=old.shape[-1]
        mat=old[:,:,:,None]*old[:,:,None,:]*r[:,:,None,None]
        rhs=old*(r-present.astype(float))[:,:,None]
        if mode in ('name','out'):
            mat,rhs=mat.cumsum(0),rhs.cumsum(0)
            if mode=='out':
                mat=mat.sum(1,keepdims=True)-mat
                rhs=rhs.sum(1,keepdims=True)-rhs
        else:
            mat,rhs=mat.sum(1,keepdims=True),rhs.sum(1,keepdims=True)
            if mode=='date':
                count=np.maximum(1,present.sum(1))
                mat/=count[:,None,None,None]
                rhs/=count[:,None,None]
            if mode=='fade':
                for i in range(1,len(f)):
                    mat[i]+=mat[i-1]*(21/22)
                    rhs[i]+=rhs[i-1]*(21/22)
            else:
                mat,rhs=mat.cumsum(0),rhs.cumsum(0)
        coef=np.linalg.solve(mat+np.eye(size),rhs[...,None])[...,0]
        return np.clip((coef*z).sum(-1),-np.log(2),np.log(2))

    base=[estimate(a),estimate(m,b),estimate(m,b,mode='date'),estimate(m,b,mode='fade'),
          estimate(a,mode='name'),estimate(a,mode='out'),estimate(a,mode='date'),estimate(a,mode='fade'),
          estimate(m,b,a*abs(a)),estimate(m,b,m*k,b*k)]
    for group in [(ones,),(ones,m,b)]:
        base.extend(estimate(*group,mode=t) for t in (('sum','date','name','fade','out') if len(group)==1 else ('sum','date','fade','name','out')))
    base.extend([estimate(m,b,avg(d),d-avg(d)),estimate(m,b,m*avg(d),b*(d-avg(d))),
                 estimate(m,b,u,u*b),estimate(m,b,avg(u),u-avg(u)),estimate(m,b,c,v),
                 estimate(m,b,avg(c),c-avg(c),avg(v),v-avg(v)),estimate(m,b,p,n),
                 estimate(m,b,np.log(x['D']/x['R']),np.log(x['C_J']/X)),
                 estimate(m,b,np.log(x['H840']/f),np.log(x['S840']/f)),
                 estimate(m,b,np.log(x['F835']/f),np.log(x['V837']/x['F835']))])
    base.extend([profile(base[1]),level(base[1])+0*f])
    base.extend(profile(base[i]) for i in (3,4,22,24,19,16,21,5))
    result=f*np.exp(np.stack(base))
    cost=np.where(present,y/X[rows,names]-r+a[rows,names],0.)
    personal=cost.cumsum(0)
    second=(cost**2).cumsum(0)
    mean=avg(personal)
    W=sigmoid(-mean)
    private=sigmoid(-personal)
    out=[f+q*(X-f) for q in (W,private,sigmoid((personal-17*mean)/16),
                              sigmoid(-mean/np.sqrt(1+avg(second))),sigmoid(-personal/np.sqrt(1+second)))]
    out.extend(f*np.exp(z) for z in (W*a,profile(W*a),profile(private*a)+level(W*a),
                                       profile(base[1])+level(W*a),profile(W*a)+level(base[3])))
    stack=np.where((present.sum(1).cumsum()>0)[None,:,None],np.stack(out),f)
    return np.concatenate([result,stack])
