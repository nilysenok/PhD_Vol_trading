"""K776. Bounded inverse-RV action. Inputs in trillionths, solve in high precision."""
import numpy as np
from mpmath import mp
from . import queue772 as r

KEYS='CSDL'
LABELS=tuple(k+'_'+t for k in KEYS for t in 'FXM')
U=r.U


def design(d):
    return [18,19,20,21] if d else [16,17]


def fit(rows,model,k):
    d=k=='D'
    cols=design(d)
    m=len(cols)
    n=len(rows)
    assert n==model['n'] and n>=3
    x=rows[:,cols].astype(object)
    sums=x.sum(0)
    factor=mp.sqrt(2) if d else mp.mpf(1)
    mean=mp.matrix(sums.tolist())/(factor*n*U)
    raw=n*x.T@x-np.outer(sums,sums)
    sigma=mp.matrix(raw.tolist())/((2 if d else 1)*(n*U)**2)
    if d:
        direct=mp.matrix([t for z in model['m'][5:] for t in (z.real,z.imag)])/factor
        v=direct
    else:
        z=model['T' if k=='S' else k]
        v=mp.matrix([z.real,z.imag])
        direct=mp.matrix([model['C'].real,model['C'].imag])
    u=mp.lu_solve(sigma+mp.eye(m)*(mp.mpf(22)/n),v)
    c=1/(4*max(mp.mpf(1),(1+mp.mpf('2e-12'))*mp.norm(u)))
    theta=-c*u
    bound=-mp.fdot(theta,direct)-2*mp.fdot(theta,sigma*theta)
    ideal=c*(1-2*c)*mp.fdot(v,u)
    if k in 'CD' and bound+mp.mpf('1e-11')<ideal:
        raise ArithmeticError('bound')
    params=dict(vnorm=float(mp.norm(v)),tnorm=float(mp.norm(theta)),c=float(c),
                bound=float(bound),ideal=float(ideal))
    return params,theta/(factor*U),mp.fdot(theta,mean)


def prepare(history,cut):
    if not history:
        return dict(days=0,rank=0,divide=0,identified=0,active=0),[(0,None,None)]*17
    dates,targets,ticker,z,y=map(np.concatenate,zip(*history))
    if not ((dates<targets)&(targets<cut)).all():
        raise ValueError('future')
    info=dict(days=len(np.unique(dates)),rank=0,divide=0,identified=0)
    records=[]
    for j in range(17):
        take=ticker==j
        obs=z[take]
        n=len(obs)
        model=r.measure(r.sums(obs,y[take]).sum(0))
        v=obs[:,16:18].astype(object)
        g=n*(v.T@v)-np.outer(v.sum(0),v.sum(0))
        info['rank']+=int(g[0,0]*g[1,1]>g[0,1]**2)
        for t in ('divide','identified'):
            info[t]+=int(model[t])
        records.append((n,obs,model))
    info['active']=int(info['days']>=22 and min(info[k] for k in ('rank','divide','identified'))==17)
    return info,records


def apply(names,state,z,xp):
    info,records=state
    if not (np.isfinite(xp)&(xp>0.)).all():
        raise ValueError('XP')
    scale=np.ones_like(xp)
    stakes={k:np.zeros_like(xp) for k in KEYS}
    params=[]
    for j,(n,rows,model) in enumerate(records):
        use=(z[:,j,0]>0)&bool(info['active'])
        mu=float(model['mu']) if info['active'] else 1.
        scale[use,j]=mu
        for k in KEYS:
            values=dict.fromkeys(('vnorm','tnorm','c','bound','ideal'),0.)
            if info['active']:
                values,coef,offset=fit(rows,model,k)
                current=z[use,j][:,design(k=='D')].tolist()
                stakes[k][use,j]=[float(mp.fdot(coef,x)-offset) for x in current]
            maximum=np.abs(stakes[k][:,j]).max()
            if maximum>0.5:
                raise ArithmeticError('stake')
            params.append(dict(ticker=names[j],signal=k,n=n,mu=mu,**values,actions=use.sum(),maximum=maximum))
    f=xp*scale
    result=dict(F0=f)
    for k,b in stakes.items():
        result[k+'_F']=f/(1+b)
        result[k+'_X']=xp/(1+b)
        result[k+'_M']=f/(1-b)
    if not all((np.isfinite(x)&(x>0.)).all() for x in result.values()):
        raise ArithmeticError('forecast')
    return result,stakes,params


def effects(y,v,f,b):
    mask=y>0
    q=np.broadcast_to(1./(17*mask.sum(0)),mask.shape)[mask]
    k=b[mask]
    linear=q*(1-y[mask]/f[mask])*k
    price=q*(k-np.log1p(k))
    gain=linear-price
    dates,index=np.unique(v[mask],return_inverse=True)
    bydate=np.bincount(index,weights=gain)
    assert price.min()>=-1.e-15
    return dict(linear=linear.sum(),price=price.sum(),gain=gain.sum(),negative=gain.clip(max=0.).sum(),
                dates=len(dates),wins=(bydate>1.e-12).sum(),top=bydate.max(),bottom=bydate.min())
