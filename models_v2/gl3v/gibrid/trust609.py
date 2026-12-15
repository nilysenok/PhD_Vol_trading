"""K612. Reliability on past aligned XP errors. No reuse between prefixes."""
import numpy as np
from .strip608 import inputs,ref,c,p,BREAK,FIELDS

CHANNELS = 'NSJ'
RULES = ('B','XP')+tuple(s+t for s in CHANNELS for t in 'RAFPCUE')


def profile(archive,cut):
    if not archive:
        return np.zeros((17,3)),np.empty(0,dtype='datetime64[D]'),np.zeros((17,3))
    who,s,v,r = [np.concatenate(a) for a in zip(*[row[:4] for row in archive])]
    if np.isnat(v).any() or (v>=cut).any() or (s>=v).any():
        raise ValueError('history')
    ok = r>0
    days,ix = np.unique(v[ok],return_inverse=True)
    err = np.full((len(days),17),np.nan)
    err[ix,who[ok]] = np.log(r[ok])
    if np.isfinite(err).sum()!=ok.sum():
        raise ValueError('duplicate label')
    last = np.flatnonzero(np.isfinite(err).all(axis=1))[-22:]
    raw = np.zeros((17,3))
    if len(last)==22:
        a = err[last]
        d = a-np.median(a,axis=0)
        raw[:,0] = np.median(abs(d),axis=0)
        raw[:,2] = np.mean(d**3,axis=0)
        for i in range(17):
            t = a[:,i]
            b = np.delete(a,i,axis=1).mean(axis=1)
            if np.ptp(t)>0. and np.ptp(b)>0.:
                e,g = t-t.mean(),b-b.mean()
                raw[i,1] = np.sum(e*g)/np.sqrt(np.sum(e*e)*np.sum(g*g))
    return raw,days[last],c(raw-np.median(raw,axis=0))


def matrix(x,score,ready):
    z,b,lag = (x[:,:,FIELDS.index(key)] for key in ('Dx','Do','De'))
    use = (x[:,:,0]>0.)&ready
    values = np.zeros((*z.shape,7))
    values[:,:,0] = use
    values[:,:,1:4] = np.stack((z,b,lag),axis=2)*use[:,:,None]
    values[:,:,4:7] = score[None,:,:]*use[:,:,None]
    return values


def design(values,rule):
    channel,method = rule
    z,b,lag = values[:,1:4].T
    a = values[:,4+CHANNELS.index(channel)]
    if method=='C':
        raise ValueError('use explicit next name')
    if method=='U':
        z = b
    if method=='E':
        z = lag
    if method=='F':
        return z[:,None]
    if method=='P':
        return a[:,None]
    if method=='A':
        return np.stack((z,a),axis=1)
    return np.stack((z,a,z*a),axis=1)


def query(x,score,ready):
    out = matrix(x,score,ready)
    return np.concatenate((out,np.roll(score,-1,axis=0)[None,:,:]*out[:,:,:1]),axis=2)


def columns(x,rule):
    if rule[1]=='C':
        return design(np.column_stack((x[:,:4],x[:,7:10])),rule[0]+'R')
    return design(x,rule)


def past(sub,names,dates,h,xp,values):
    y,tp = p.labels(sub,dates,names,h)
    good = np.isfinite(y)&(y>=0.)&~np.isnat(tp)
    good &= ~((tp==BREAK)&(np.array(names)=='IRAO'))
    j,i = np.where(good)
    return i,dates[j],tp[j,i],y[j,i]/xp[j,i],values[j,i]


def solve(X,y,w):
    def objective(b):
        log = np.einsum('ij,j->i',X,b)
        scaled = y*np.exp(-log)
        cost = np.sum(w*(scaled+log))+11*np.sum(b*b)
        grad = np.einsum('ij,i->j',X,w*(1.-scaled))+22*b
        hess = np.einsum('ij,ik,i->jk',X,X,w*scaled)+22*np.eye(len(b))
        return cost,grad,hess
    b = np.zeros(X.shape[1])
    v,g,m = objective(b)
    for _ in range(60):
        if np.linalg.norm(g)<1.e-11:
            break
        d = np.linalg.solve(m,g)
        for k in range(48):
            scale = .5**k
            candidate = b-scale*d
            val,a,h = objective(candidate)
            if val<=v-1.e-4*scale*np.sum(d*g) or (
                    val<=v+1.e-13*max(1.,abs(v)) and np.linalg.norm(a)<np.linalg.norm(g)):
                v,g,m,b = val,a,h,candidate
                break
        else:
            break
    if not np.linalg.norm(g)<=1.e-9:
        raise ArithmeticError('score')
    return b,np.linalg.norm(g)


def estimate(archive,names,cut):
    _,s,v,r,x = [np.concatenate(a) for a in zip(*archive)]
    if (s>=v).any() or (v>=cut).any() or np.isnat(v).any():
        raise ValueError('immature')
    ok = x[:,0]>0.
    days,ix,count = np.unique(s[ok],return_inverse=True,return_counts=True)
    wt = 1./count[ix]
    np.testing.assert_allclose(np.bincount(ix,weights=wt),np.ones(len(days)))
    params,rows = {},[]
    for rule in RULES[2:]:
        data = columns(x[ok],rule)
        if len(days)>=22:
            coef,grad = solve(data,r[ok],wt)
        else:
            coef,grad = np.zeros(data.shape[1]),0.
        sig = np.linalg.svd(data,compute_uv=False)
        rank = (sig>1.e-10*sig[0]).sum() if len(sig) else 0
        params[rule] = len(days)>=22,coef
        rows.append(dict(rule=rule,n=ok.sum(),dates=len(days),last=str(v[ok].max()) if ok.any() else '',
                    rank=rank,grad=grad,**dict(zip(('b0','b1','b2'),np.pad(coef,(0,3-len(coef)))))))
    return params,rows


def issue(x,xp,b,params,names):
    z = {'B':b,'XP':xp}
    counts = []
    for rule,(ok,coef) in params.items():
        data = columns(x.reshape(-1,10),rule)
        f = xp*np.exp(np.einsum('ij,j->i',data,coef).reshape(xp.shape))
        if not (np.isfinite(f)&(f>0.)).all():
            raise ValueError('forecast')
        z[rule] = f
        for i,t in enumerate(names):
            changed = np.sum(abs(f[:,i]-xp[:,i])>1.e-14+1.e-10*xp[:,i])
            counts.append(dict(ticker=t,rule=rule,active=np.sum(x[:,i,0]>0.) if ok else 0,
                               different=changed))
    return z,counts
