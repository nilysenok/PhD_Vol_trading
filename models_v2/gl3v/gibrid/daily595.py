"""К598. Predictable Gamma precision based on earlier one-day innovations."""
from fractions import Fraction
import numpy as np
from . import state592 as old

RULES = ('XP','E','ED','EF','R','RD','RF','T','TD','TF')
SIGNALS = 'ERT'


def move(a,b):
    num_a,den_a = float(a).as_integer_ratio()
    num_b,den_b = float(b).as_integer_ratio()
    x,y = num_a*den_b,num_b*den_a
    z = 2*10**9*(y-x)
    n,r = divmod(z,x+y)
    return n+int(2*r>x+y or (2*r==x+y and n%2==1))


def daily(t,prices):
    # The integer ratio makes quantization invariant to a common exact scale.
    starts = np.r_[0,np.flatnonzero(np.diff(t)!=np.timedelta64(10,'m'))+1,len(t)]
    msk = ((t-t.astype('datetime64[D]'))//np.timedelta64(10,'m')).astype(int)
    energy = [0,0]
    reverse = [0,0]
    pairs = [0,0]
    area = slots = power = nonzero = total = 0
    for a,b in zip(starts[:-1],starts[1:]):
        z = [move(prices[j-1],prices[j]) for j in range(a+1,b)]
        for j,r in enumerate(z,a+1):
            if r:
                nonzero += 1
                power += r*r
                slots += int(msk[j])
                area += int(msk[j])*r*r
        n = len(z)//2
        total += sum(x*x for x in z[:2*n])
        for k,it in enumerate((zip(z[:2*n:2],z[1:2*n:2]),zip(z[:n],z[n:2*n]))):
            for r,w in it:
                energy[k] += abs(r*r-w*w)
                if r*w:
                    pairs[k] += 1
                    reverse[k] += int(r*w<0)
    return ([Fraction(a,total) for a in energy] if total else [None,None])+(
        [Fraction(r,n) for r,n in zip(reverse,pairs)] if min(pairs)>0 else [None,None])+(
        [Fraction(area,power),Fraction(slots,nonzero)] if power else [None,None]),(
            len(t)-len(starts)+1,len(starts)-2,nonzero)


def lagged(values):
    out = np.full((len(values)+1,6),-1,dtype=int)
    for i in range(6,len(values)+1):
        for j,w in enumerate(zip(*values[i-6:i])):
            if None not in w:
                out[i,j] = int(w[-1]>sorted(w[:-1])[2])
    if not np.array_equal(out[:,::2]<0,out[:,1::2]<0):
        raise ValueError('common support')
    return out


def series(time,prices,name):
    if (np.any(time[1:]<=time[:-1]) or not np.isfinite(prices).all() or
            not np.all(prices>0)):
        raise ValueError('prices')
    d,idx = np.unique(time.astype('datetime64[D]'),return_index=True)
    values,meta = [],[]
    for day,a,b in zip(d,idx,np.r_[idx[1:],len(time)]):
        row,counts = daily(time[a:b],prices[a:b])
        values.append([None]*6 if name=='IRAO' and day==old.BREAK else row)
        meta.append(counts)
    return d,lagged(values),values,meta


def train(stats,bits):
    # rows of stats are (ratio, Z). Invalid measurement is absent.
    rows = []
    est = np.ones((3,5))
    ok = np.zeros(3,bool)
    for k,s in enumerate(SIGNALS):
        a,b = bits[:,2*k:2*k+2].T
        use = (a>=0)&(b>=0)&np.isfinite(stats).all(axis=1)
        support = []
        for j,mask in enumerate((a==0,a==1,b==0,b==1,use)):
            y,z = stats[use&mask].T
            n = len(y)
            prior = 44 if j==4 else 22
            t = (prior+z.sum())/(prior+n)
            if abs(t-1/22.)<1.e-12:
                raise ArithmeticError('floor requires audit')
            est[k,j] = 1./max(1./22,t)
            power = z+1
            r = y.mean() if n else np.nan
            w = power.mean() if n else np.nan
            high = power.max() if n else np.nan
            rows.append(dict(signal=s,group=('M0','M1','D0','D1','F')[j],n=n,
                             sumz=z.sum(),t=t,shape=est[k,j],floor=int(t<1/22.),
                             r=r,power=w,adjusted=w/r**2-1 if r>0 else np.nan,
                             high=high,share=high/power.sum() if w>0 else np.nan))
            support.append(n)
        ok[k] = min(support)>=22
        for row in rows[-5:]:
            row['ready'] = int(ok[k])
    return est,ok,rows


def assign(params,flags):
    out = np.ones((len(flags),10))
    for k in range(3):
        a,b = flags[:,k*2:k*2+2].T
        idx = np.flatnonzero(params[1][:,k]&(a>=0)&(b>=0))
        w = params[0][:,k]
        out[idx,1+3*k] = w[idx,a[idx]]
        out[idx,2+3*k] = w[idx,b[idx]+2]
        out[idx,3+3*k] = w[idx,4]
    return out


def advance(state,q,v,alpha,obs):
    l,z,ll,lz,zz = state
    l = l-.5*q
    z = old.PHI*z
    ll = ll+q
    lz = old.PHI*lz
    zz = old.PHI**2*zz+(1.-old.PHI**2)*v
    a = l+z-v*.5
    V = ll+2*lz+zz
    if not (V>0).all():
        raise ValueError('prior')
    y = np.broadcast_to(obs[:,None],a.shape)
    b,C = a.copy(),V.copy()
    zero = y==0
    b[zero] -= V[zero]*alpha[zero]
    mask = y>0
    if mask.any():
        mu,t,u = a[mask],V[mask],y[mask]
        w = old.wrightomega(np.log(t)+np.log(alpha[mask])+np.log(u)+alpha[mask]*t-mu)
        center = mu-alpha[mask]*t+w
        d = np.sqrt(t/(1+w))[:,None]*old.R
        logp = old.LW+(w/t)[:,None]*(.5*d*d-d-np.expm1(-d))
        p = np.exp(logp-logp.max(axis=1,keepdims=True))
        p /= p.sum(axis=1,keepdims=True)
        adj = (d*p).sum(axis=1)
        b[mask] = center+adj
        C[mask] = ((d-adj[:,None])**2*p).sum(axis=1)
    k,j = (ll+lz)/V,(zz+lz)/V
    dl,dv = b-a,C-V
    ans = np.array([l+k*dl,z+j*dl,ll+k*k*dv,lz+k*j*dv,zz+j*j*dv])
    _,_,x,y,r = ans
    if not np.isfinite(ans).all() or np.any(x+r-np.hypot(x-r,2*y)<-2.e-12):
        raise ArithmeticError('state')
    return ans,a[:,0],V[:,0]


def initial(panel,names,cut):
    prior = panel.loc[panel.date.to_numpy('datetime64[D]')<cut]
    given = old.filter_block(prior,names,cut,np.array([cut]))
    state = given[0][:,0,:,-1:]
    pars = given[-1][1][:,2]
    q,v = pars[:,0:1],pars[:,1:2]
    if not given[2].all():
        raise ValueError('insufficient XP')
    return np.repeat(state,len(RULES),axis=2),q,v


def runblock(panel,names,cut,end,days,archive,flags,prior):
    if days[0]<cut or days[-1]>end:
        raise ValueError('boundaries')
    start,q,v = prior
    regs,ok,params = [],[],[]
    keys,values,signals,indices = [],[],[],[]
    for i,t in enumerate(names):
        z = panel.loc[panel.ticker.eq(t)]
        dates = z.date.to_numpy('datetime64[D]')
        a,b = dates.searchsorted(cut),dates.searchsorted(end,side='right')
        prior_end = int(np.searchsorted(dates[:a],np.datetime64('2014-10-01')))
        stats = archive[t]
        if len(stats)!=a-prior_end:
            raise ValueError((t,len(stats),a-prior_end))
        est,ready,rows = train(stats,flags[t][prior_end:a])
        params.extend(dict(ticker=t,**row) for row in rows)
        regs.append(est)
        ok.append(ready)
        u = z.rv.to_numpy(float)[a:b].copy()
        d = dates[a:b]
        if t=='IRAO':
            u[d==old.BREAK] = np.nan
        keys.append(d)
        values.append(u)
        signals.append(flags[t][a:b])
        indices.append(d.searchsorted(days))
    counts = np.array([len(d) for d in keys])
    size = int(counts.max())
    steps = np.zeros((size+1,*start.shape))
    steps[0] = start
    response = np.full((size,len(names),5),np.nan)
    assigned = np.ones((size,len(names),len(RULES)))
    for j in range(size):
        ids = np.flatnonzero(counts>j)
        sel = np.array([signals[i][j] for i in ids])
        weights = assign((np.array(regs)[ids],np.array(ok)[ids]),sel)
        y = np.array([values[i][j] for i in ids])
        weights[~np.isfinite(y)] = 1.
        nxt,a,V = advance(steps[j][:,ids],q[ids],v[ids],weights,y)
        steps[j+1][:,ids] = nxt
        F = np.exp(a+V*.5)
        r = y/F
        response[j,ids] = np.column_stack((a,V,F,r,np.exp(-V)*r*r-1.))
        assigned[j,ids] = weights
    issued = steps[np.array(indices).T,:,np.arange(len(names)),:].transpose(2,0,1,3)
    history = {t:response[:n,i] for i,(t,n) in enumerate(zip(names,counts))}
    return issued,v,params,history,assigned,keys


def forecasts(out,b,h):
    pred = old.forecast(out[0],out[1],h)
    return {'B':b,**{key:pred[:,:,k] for k,key in enumerate(RULES)}}
