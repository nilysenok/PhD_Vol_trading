"""K608. Distinguish forecastable midpoint occupancy from subsequent transitions."""
import numpy as np
from .severity603 import inputs,past,ref,state
from .state592 import BREAK
from .revisions596 import logmean

CHANNELS = 'FRL'
RULES = ('B','XP')+tuple(s+t for s in CHANNELS for t in 'AOTUE')


def midpoint(sample,history,sub,names,h):
    i,v,z,k = sample
    s,w = np.empty_like(v),np.full_like(v,np.datetime64('NaT'))
    y,base = np.empty_like(z),np.empty_like(z)
    j = (h+1)//2
    for u,name in enumerate(names):
        ids = i==u
        if not ids.any():
            continue
        axis,_,states,var = history[u]
        obs = sub[sub.ticker.eq(name)]
        pos = axis.searchsorted(v[ids])-h
        if (pos<0).any() or (axis[pos+h]!=v[ids]).any():
            raise ValueError('clock')
        s[ids] = axis[pos]
        w[ids] = axis[pos+j-1]
        dates = obs.date.to_numpy('datetime64[D]')
        loc = dates.searchsorted(w[ids])
        if (dates[loc]!=w[ids]).any():
            raise ValueError('midpoint')
        y[ids] = obs.rv.to_numpy(float)[loc]
        if name=='IRAO':
            y[ids&(w==BREAK)] = np.nan
        base[ids] = np.exp(logmean(states[:,pos],var,j))
    if (s>w).any() or (w>=v).any() or not (np.isfinite(base)&(base>0.)).all():
        raise ValueError('midpoint')
    hit = np.where(np.isfinite(y),(y/base>1.).astype(int),-1)
    return (*sample,s,w,y,base,hit)


def signal(code,ch):
    m = (code&4)>0
    w = (code&1)>0
    return {'F':m^w,'R':m,'L':w}[ch].astype(int)


def transition(pi):
    q = pi[1].sum()
    return q,pi[1,1]/q,pi[0,1]/pi[0].sum()


def learn(z,hit,x,ch):
    end = z>1.
    n = len(z)
    m = np.sqrt(max(n,1))
    cells = np.bincount(4*x+2*hit+end,minlength=8).reshape((2,2,2))
    nx = cells.sum(axis=(1,2))
    totals = cells.sum(axis=0)
    status = ('short' if n<22 else 'end' if totals.sum(axis=0).min()==0 else
              'mid' if totals.sum(axis=1).min()==0 else 'x' if nx.min()==0 else 'ok')
    joint = (totals+.5)/(n+2.)
    a = (z[~end].sum()+.5)/(np.sum(~end)+1.)
    b = (z[end].sum()+2.)/(np.sum(end)+1.)
    p = joint[:,1].sum()
    q,r,l = transition(joint)
    levels = np.empty((2,4))
    records = []
    for t in (0,1):
        cond = (cells[t]+m*joint)/(nx[t]+m)
        u,v,w = transition(cond)
        main = {'F':u*r+(1.-u)*l,'R':q*v+(1.-q)*l,'L':q*r+(1.-q)*w}[ch]
        other = {'F':q*v+(1.-q)*w,'R':q*r+(1.-q)*w,'L':q*v+(1.-q)*l}[ch]
        total = u*v+(1.-u)*w
        direct = (cells[t,:,1].sum()+m*p)/(nx[t]+m)
        if abs(total-direct)>1.e-12:
            raise ValueError('direct')
        levels[t,:3] = a+(b-a)*np.array([main,other,total])
        levels[t,3] = (z[x==t].sum()+m*(a+(b-a)*p))/(nx[t]+m)
        records.append(dict(x=t,status=status,n=n,a=a,b=b,q=q,r=r,l=l,nx=nx[t],
                            n00=cells[t,0,0],n01=cells[t,0,1],n10=cells[t,1,0],
                            n11=cells[t,1,1],qx=u,rx=v,lx=w))
    freq = (nx+1.)/(n+2.)
    factor = levels/(freq[:,None]*levels).sum(axis=0) if status=='ok' else np.ones((2,4))
    if not (np.isfinite(factor)&(factor>0.)).all() or np.max(abs((factor*freq[:,None]).sum(axis=0)-1.))>1.e-12:
        raise ValueError('normalization')
    for t in (0,1):
        records[t].update(zip('AOTU',factor[t]))
    return status,factor,records


def estimate(archive,names,cut):
    who,v,z,k,s,w,y,base,hit = [np.concatenate(a) for a in zip(*archive)]
    if (v>=cut).any() or np.isnat(v).any() or (w>=v).any() or (s>w).any():
        raise ValueError('immature')
    params,rows = {},[]
    for i,name in enumerate(names):
        ids = (who==i)&(hit>=0)
        last = str(v[ids].max()) if ids.any() else ''
        for ch in CHANNELS:
            status,factor,records = learn(z[ids],hit[ids],signal(k[ids],ch),ch)
            params[i,ch] = (status,factor)
            rows.extend(dict(ticker=name,signal=ch,last=last,**row) for row in records)
    return params,rows


def issue(x,xp,b,params,names):
    z = {'B':b,'XP':xp}
    counts = []
    code = state(x)
    for rule in RULES[2:]:
        c = rule[0]
        j = 'AOTU'.index(rule[1]) if rule[1]!='E' else 0
        xs = code[:,:,0 if rule[1]=='E' else 1]
        flag = signal(xs,c)
        level = xp.copy()
        for i,name in enumerate(names):
            status,weights = params[i,c]
            use = xs[:,i]>=0
            level[use,i] *= weights[flag[use,i],j]
            changed = np.sum(abs(level[:,i]-xp[:,i])>1.e-14+1.e-10*xp[:,i])
            counts.append(dict(rule=rule,ticker=name,status=status,missing_x=(~use).sum(),
                               active=use.sum() if status=='ok' else 0,different=changed))
        z[rule] = level
    return z,counts
