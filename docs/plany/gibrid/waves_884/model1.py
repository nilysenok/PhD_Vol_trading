"""884–933. Predictors use released expert panels and completed quarters only."""
import numpy as np

BANK = "L_J XP C_J D R F835 V837 N838 S839 S840 S841".split()


def bank(x):
    return np.stack([x[name] for name in BANK], axis=2)


def mean(a):
    return a.mean(1, keepdims=True)


def diff(a):
    return np.diff(a, axis=0, prepend=a[:1])


def shock(a):
    state = a[0]
    z = np.empty_like(a)
    for i, row in enumerate(a):
        z[i] = row-state
        state = (4*state+row)/5
    return z


def features(x, s):
    f = x['L_J']
    def r(a, b):
        return np.log(x[a]/x[b])
    def local(q):
        return q-mean(q)
    def columns(*args):
        return np.stack(np.broadcast_arrays(f, *args)[1:], axis=2)
    g = np.log(bank(x)/f[..., None])
    l = np.log(f)
    c, v = g.mean(2), g.std(2)
    m, b = mean(l), local(l)
    a, p, n, e = r('XP', 'L_J'), r('S841','K841'), r('S839','K839'), r('S840','K840')
    d = diff(l)
    days = s.astype('datetime64[D]').astype(int)[:, None]
    week = 2*np.pi*((days+3)%7)/7
    year = 2*np.pi*days/365.25
    gap = np.maximum(0, diff(days)-1)
    return [
        columns(a,c,v), columns(mean(a),local(a)), columns(d,diff(d)),
        columns(shock(l),shock(d)), columns(shock(l),abs(shock(l))),
        columns(shock(c),shock(v)), columns(shock(m),local(shock(l)),shock(m)*b),
        columns(d*c,d*v), columns(a,a*abs(a)), columns(shock(a),shock(a)*shock(l)),
        columns(p,n,e), columns(mean(p),local(p),p*b), columns(shock(p),shock(n),shock(e)),
        columns(p*n,n*e,p*e), columns(r('V837','F835'),r('V838','K838'),r('L841','A841')),
        columns(r('I839','K839'),r('A838','K838'),r('C840','K840')),
        columns(r('D','R'),r('C_J','XP'),r('T0','XP')),
        columns(mean(c),mean(v),local(c),local(v)), columns(b,b*b,b*mean(v)),
        columns((g>1e-10).mean(2)-(g< -1e-10).mean(2),g.max(2)+g.min(2)-2*c),
        columns(diff(m),mean(abs(d)),local(d)),columns(local(d)*mean(d),local(d)*mean(abs(d))),
        columns(mean(d)-np.median(d,axis=1,keepdims=True),np.ptp(d,axis=1,keepdims=True)),
        columns(mean(np.sign(d)),mean(d)**2), columns(mean(d)*a,mean(d)*c,mean(d)*p),
        columns(np.sin(week),np.cos(week)), columns(np.sin(year),np.cos(year)), columns(gap,gap*a),
        columns(d,d*mean(v),d*local(v)),
        columns(mean(shock(l)),mean(shock(c)),mean(shock(p)),mean(shock(n)),mean(shock(e)))
    ]


def weights(c):
    w = np.exp(c.min(axis=-1,keepdims=True)-c)
    return w/w.sum(axis=-1,keepdims=True)


def pooled(x,history):
    data = bank(x)
    f = x['L_J']
    prev = [bank(z) for z,_,_ in history]
    y = np.concatenate([t for _,_,t in history])
    mask = y>0
    forecast = np.concatenate(prev)
    q = np.divide(y[...,None], forecast, out=np.ones_like(forecast), where=mask[...,None])
    loss = q-1-np.log(q)
    blocks = np.array([a.sum(0) for a in np.split(loss, np.cumsum([len(v) for v in prev[:-1]]))])
    c = blocks.sum(0)
    avg = c.mean(0)
    own, allw, leave = weights(c),weights(avg),weights((17*avg-c)/16)
    n = mask.sum(0)[:,None]
    adjusted = c*n.mean()/np.maximum(n,1)
    group = blocks-blocks.mean(1,keepdims=True)
    var = group.var(0).mean(1,keepdims=True)/len(history)
    signal = (group.mean(0)**2).mean(1,keepdims=True)
    shrink = np.where((signal>1e-20)&(len(history)>1),np.maximum(0,1-var/np.maximum(signal,1e-20)),0)
    desc = np.log(forecast/forecast[:,:,:1]).mean(0)
    dist = np.sum((desc[:,None]-desc[None,:])**2,axis=2)
    np.fill_diagonal(dist,np.inf)
    near = c[np.argsort(dist,axis=1,kind='stable')[:,:4]].mean(1)
    last = blocks[-4:].sum(0)
    ws = [(own.sum(0)-own)/16, (leave.sum(0)-leave)/16, weights(last),weights(last.mean(0)),
          weights(adjusted),weights(adjusted.mean(0)),shrink*own+(1-shrink)*allw,weights(near),
          weights(np.median(c-c[:,:1],axis=0)),weights(np.median(blocks-blocks[:,:,:1],axis=1).sum(0))]
    def mix(w,arr=data):
        return np.sum(w*arr,axis=2)
    def profile(p):
        return p*mean(f/p)
    p = mix(allw)
    u = mean(f[...,None]/data)
    eg = mix(allw,u*data)
    up = 1/mix(allw,u/f[...,None])
    result = [mix(w) for w in ws]
    result.extend([np.exp(mix(allw,np.log(data))),1/mix(allw,1/data),profile(p),f/mean(f/p),
                   profile(mix(own)),profile(mix(leave)),eg,mix(own,f[...,None]/u),eg*up/f])
    t = (forecast[:,:,:1]/forecast)[mask]
    r = y[mask]/forecast[:,:,0][mask]
    logits = np.zeros(len(BANK))
    if len(r):
        for _ in range(12):
            residual = r-1/(t*weights(logits)).sum(1)
            logits += (t*residual[:,None]).mean(0)
    result.append(1/mix(weights(logits),1/data))
    return result,own,leave


def fit(z, r):
    gram = np.einsum('ki,kj,k->ij',z,z,r)
    return np.linalg.solve(gram+17*np.eye(z.shape[1]),np.einsum('ki,k->i',z,r-1))


def issue(x,s,h,history):
    f = x['L_J']
    if not history:
        return np.broadcast_to(f,(50,*f.shape)).copy()
    out,_,_ = pooled(x,history)
    past = [features(z,t) for z,t,_ in history]
    ratio = np.concatenate([y/z['L_J'] for z,_,y in history])
    m = ratio>0
    for new, old in zip(features(x,s),zip(*past)):
        b = fit(np.concatenate(old)[m],ratio[m])
        d = np.einsum('ijk,k->ij',new,b)
        out.append(f*np.exp(np.clip(d,-np.log(2),np.log(2))))
    return np.stack(out)
