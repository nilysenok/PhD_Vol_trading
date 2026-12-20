"""Half the level-profile interaction goes to each contribution by construction."""
import numpy as np


def prob(x):
    return 1/(1+np.exp(-np.clip(x,-40.,40.)))


def issue(x):
    j=x['origin']
    present=j>=0
    if np.any(j>=np.arange(j.shape[1])[None,:,None]) or not np.array_equal(present,x['seen']>0):
        raise ValueError('CLOCK')
    # expert pair, term, time, firm
    d=np.stack([x[k] for k in ('L_J','A','A','A','A')])
    e=np.stack([x[k] for k in ('H840','H840','XP','V838','B')])
    q=np.log(e/d)
    u=-np.log(np.exp(-q).mean(-1,keepdims=True))
    p=q-u

    def old(z):
        return np.take_along_axis(z,j[None].clip(min=0),axis=2)

    r=x['seen']/old(d)
    def evidence(z,ratio=r):
        b=old(z)
        return np.where(present,-b-ratio*np.expm1(-b),0.)

    c,s,b=evidence(q),evidence(u),evidence(p)
    f=(s+c-b)*.5
    g=c-f
    rel=r*present.sum(-1,keepdims=True)/np.where(present.any(-1,keepdims=True),r.sum(-1,keepdims=True),1.)
    def weight(v):
        return prob(v.mean(-1,keepdims=True).cumsum(axis=2))

    def shared(v):
        return weight(v.sum(1,keepdims=True)/np.maximum(present.sum(0),1))

    daily=c.mean(-1,keepdims=True)
    faded=daily.copy()
    regime=np.empty_like(daily)
    prob0=.5
    for t in range(daily.shape[2]):
        if t:
            faded[:,:,t]+=(21/22)*faded[:,:,t-1]
        prior=prob0+(1-2*prob0)/22
        prob0=prob(np.log(prior/(1-prior))+daily[:,:,t])
        regime[:,:,t]=prob0

    shifts=[q*weight(c),q*prob(faded),q*regime,q*weight(17*c),
            u*weight(s)+p*weight(b),u*weight(f)+p*weight(g),
            u*weight(f)+p*prob(g.cumsum(axis=2)),u*shared(f)+p*shared(g),
            q*weight(evidence(q,rel)),u*weight(17*f)+p*weight(g)]
    out=d[:,None]*np.exp(np.stack(shifts,axis=1))
    return out.reshape(50,*j.shape)
