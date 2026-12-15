"""K605. Transport an odds ratio, preserving the destination forecast."""
import numpy as np
from . import pair591 as p,repeat601 as ref
from .state592 import BREAK

H = (1,5,22)
N = 17
SIGNALS = 'MJW'
FAMILY = ('B','X')
RULES = ('B','XP')+tuple(s+g+k for s in SIGNALS for g in FAMILY for k in 'REUD')
EPS = 1.e-10


def measurement(y,jump):
    y = list(map(int,np.rint(y*1.e12)))
    jump = list(map(int,np.rint(jump*1.e12)))
    old,new = sum(y[:-5]),sum(y[-5:])
    if min(old,new)<=0:
        return -1,-1
    return int(17*new>5*old),int(sum(jump[-5:])*old>sum(jump[:-5])*new)


def inputs(panel,names,dates):
    clock = np.unique(panel.date.to_numpy('datetime64[D]'))
    flag = np.full((len(clock),N,2),-1,int)
    before = np.zeros((len(dates),N,2),int)
    for i,name in enumerate(names):
        z = panel[panel.ticker.eq(name)]
        days = z.date.to_numpy('datetime64[D]')
        y,jump = z.rv.to_numpy(float),z.jump.to_numpy(float)
        eligible = (y>0)&~((days==BREAK)&(name=='IRAO'))
        loc = clock.searchsorted(days)
        for k in range(21,len(days)):
            sl = slice(k-21,k+1)
            if eligible[sl].all():
                flag[loc[k],i] = measurement(y[sl],jump[sl])
        where = days.searchsorted(dates)
        if (where<2).any():
            raise ValueError('history')
        before[:,i,:] = loc[where[:,None]+np.arange(-2,0)]
    x = np.full((len(dates),N,2,3),-1,int)
    masks = np.zeros((len(dates),N),int)
    for row in range(len(dates)):
        for i in range(N):
            values = flag[before[row,i]]
            good = (values[:,:,0]>=0).all(axis=0)
            if not good[i]:
                continue
            good[i] = False
            masks[row,i] = np.sum(1<<np.flatnonzero(good))
            if good.sum()<12:
                continue
            majority = 2*values[:,good,0].sum(axis=1)>good.sum()
            x[row,i,:,0] = majority
            x[row,i,:,1] = values[:,i,1]
            x[row,i,:,2] = majority!=values[:,i,0]
    return x,masks


def past(panel,names,dates,h,b,xp,x):
    y,tp = p.labels(panel,dates,names,h)
    ok = np.isfinite(y)&(y>=0.)&~np.isnat(tp)&(x[:,:,0,0]>=0)
    ok &= ~((tp==BREAK)&(np.array(names)=='IRAO'))
    j,i = np.where(ok)
    return i,tp[j,i],y[j,i]/b[j,i],xp[j,i]/b[j,i],x[j,i,1]


def estimate(archive,names,cut):
    who,v,r,ratio,sigs = [np.concatenate(a) for a in zip(*archive)]
    if (v>=cut).any() or np.isnat(v).any():
        raise ValueError('immature')
    params = {}
    records = []
    for i,name in enumerate(names):
        rows = who==i
        y = r[rows]
        hi = y>1.
        a = (y[~hi].sum()+.5)/((~hi).sum()+1.)
        b = (y[hi].sum()+2.)/(hi.sum()+1.)
        for k,s in enumerate(SIGNALS):
            x = sigs[rows,k]
            u = np.bincount(hi*2+x,minlength=4)
            c = u.reshape(2,2).sum(axis=0)
            psi = ((u[3]+.5)*(u[0]+.5))/((u[1]+.5)*(u[2]+.5))
            ok = bool(len(y)>=22 and hi.any() and (~hi).any() and c.min()>0)
            direct = (np.bincount(x,weights=y,minlength=2)+1.)/(c+1.)
            freq = (u[2:]+.5)/(c+1.)
            for tag in FAMILY:
                group = (ratio[rows]>1.+EPS) if tag=='X' else np.zeros(len(y),bool)
                cells = np.bincount(2*group+x,minlength=4).reshape(2,2)
                nu = (cells[:,1]+1.)/(2.+cells.sum(axis=1))
                params[s+tag,i] = (ok,a,b,psi,nu,cells.min(axis=1)>0,freq,direct)
                records.append(dict(ticker=name,rule=s+tag,n=len(y),last=str(v[rows].max()) if rows.any() else '',
                    ready=ok,a=a,b=b,psi=psi,nu0=nu[0],nu1=nu[1],
                    n00=u[0],n01=u[1],n10=u[2],n11=u[3],
                    g00=cells[0,0],g01=cells[0,1],g10=cells[1,0],g11=cells[1,1]))
    return params,records


def table(p,nu,psi):
    if psi==1.:
        return np.stack((p,p),axis=1)
    left,right = np.maximum(0.,p+nu-1.),np.minimum(p,nu)
    for _ in range(64):
        mid = (left+right)*.5
        plus = mid*(1.-p-nu+mid)>psi*(p-mid)*(nu-mid)
        left,right = np.where(plus,left,mid),np.where(plus,mid,right)
    t = (left+right)*.5
    probs = np.stack(((p-t)/(1.-nu),t/nu),axis=1)
    if np.any((probs<0.)|(probs>1.)|~np.isfinite(probs)):
        raise ValueError('probabilities')
    return probs


def issue(x,xp,b,params,names):
    pred = dict(B=b,XP=xp)
    diagnostics = []
    for k,s in enumerate(SIGNALS):
        for tag,parent in zip(FAMILY,(b,xp)):
            key = s+tag
            for mode in 'REUD':
                pred[key+mode] = parent.copy()
            for i,name in enumerate(names):
                ok,a,h,psi,nu,support,freq,direct = params[key,i]
                q = parent[:,i]/b[:,i]
                group = (q>1.+EPS).astype(int)
                ready = x[:,i,1,k]>=0
                rejected = ~ready|np.full(len(x),not ok,bool)
                miss = ~rejected&~support[group]
                outside = ~rejected&~miss&~((q>a+EPS)&(q<h-EPS))
                use = np.flatnonzero(~(rejected|miss|outside))
                if len(use):
                    z = nu[group[use]]
                    early,current = x[use,i,:,k].T
                    pr = table((q[use]-a)/(h-a),z,psi)
                    levels = b[use,i,None]*(a+(h-a)*pr)
                    np.testing.assert_allclose((1.-z)*levels[:,0]+z*levels[:,1],
                                               parent[use,i],atol=1.e-14,rtol=1.e-10)
                    j = np.arange(len(use))
                    if psi!=1.:
                        pred[key+'R'][use,i] = levels[j,current]
                        pred[key+'E'][use,i] = levels[j,early]
                    pred[key+'U'][use,i] = b[use,i]*(a+(h-a)*freq[current])
                    pred[key+'D'][use,i] = b[use,i]*direct[current]
                changed = np.sum(abs(pred[key+'R'][:,i]-parent[:,i])>1.e-14+EPS*parent[:,i])
                diagnostics.append(dict(ticker=name,rule=key,missing_x=(~ready).sum(),
                    no_table=(rejected&ready).sum(),no_group=miss.sum(),outside=outside.sum(),
                    active=len(use),different=changed))
    for value in pred.values():
        if not (np.isfinite(value)&(value>0.)).all():
            raise ValueError('invalid')
    return pred,diagnostics


def transfer(y,pred):
    ok = y>0.
    weights = ok/(N*ok.sum(axis=0))
    y = np.where(ok,y,0.)
    b,xp = pred['B'],pred['XP']
    for s in SIGNALS:
        m,n = pred[s+'BR']/b,pred[s+'XR']/xp
        same = y*(1./xp-1./b)*(1.-1./m)
        recalc = y/xp*(1./m-1./n)+np.log(m/n)
        total = y/xp*(1.-1./n)-np.log(n)-y/b*(1.-1./m)+np.log(m)
        np.testing.assert_allclose(same+recalc,total,atol=1.e-11,rtol=1.e-10)
        yield dict(signal=s,same=(weights*same).sum(),recalc=(weights*recalc).sum(),
                   difference=(weights*total).sum())
