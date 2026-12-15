"""К601. Distinct estimates for the mass and timing of expected daily variance."""
import numpy as np
from . import option597 as base
from .state592 import BREAK

A = (12.-np.arange(1,24))/11.
C = A*A-4./11.
ORDER = np.r_[np.column_stack((np.arange(11),np.arange(12,23))).ravel(),11]
SPECS = {'M':(9,None),'E':(10,None),'R':(11,None),'U':(14,None),
         'S':(11,A),'P':(11,A[ORDER]),'C':(14,C),'H':(14,C[ORDER]),'T':(12,A),'O':(15,C)}
RULES = ('B','XP',*SPECS,'MS','MC')
K = [1,5,22]


def features(histories,axis,grid):
    x,mask,check = base.predictors(histories,axis,grid)
    values = np.empty((len(axis),17,23))
    for i,(d,_,path,v) in enumerate(histories):
        current = path[:,d.searchsorted(axis)]
        values[:,i] = np.stack([np.exp(base.logmean(current,v,k)) for k in range(1,24)],axis=1)
    np.testing.assert_array_equal(values[:,:,K],check)
    return x,mask,values


def training(panel,names,dates,x,curve):
    result = []
    for i,name in enumerate(names):
        z = panel[panel.ticker.eq(name)]
        d = z.date.to_numpy('datetime64[D]')
        ix = d.searchsorted(dates)
        rows = np.flatnonzero((ix+22<len(d))&(x[:,i,0]==1.))
        rows = rows[d[ix[rows]]==dates[rows]]
        grid = ix[rows,None]+np.arange(23)
        if name=='IRAO':
            good = ~(d[grid]==BREAK).any(axis=1)
            rows,grid = rows[good],grid[good]
        y = z.rv.to_numpy(float)[grid]
        if not np.all(np.isfinite(y)&(y>=0.)):
            raise ValueError('label')
        result.append((x[rows,i],curve[rows,i],y,d[grid[:,-1]]))
    return result


def normalized(f,z):
    a = np.log(f)+z
    e = np.exp(a-a.max(axis=1,keepdims=True))
    return e/e.sum(axis=1,keepdims=True)


def derivatives(b,x,a,f,y):
    yn = y/f.sum(axis=1,keepdims=True)
    total = yn.sum(axis=1)
    pi = normalized(f,(b*x)[:,None]*a)
    mu = (pi*a).sum(axis=1)
    var = (pi*(a-mu[:,None])**2).sum(axis=1)
    return ((x*(total*mu-(yn*a).sum(axis=1))).sum()+22.*b,
            (x*x*total*var).sum()+22.)


def fit(x,a,f,y):
    if len(x)<22:
        return 0.,np.nan
    if a is None:
        w,norm = base.solve(x[:,None],y.sum(axis=1)/f.sum(axis=1))
        return float(w[0]),norm
    # Positive curvature brackets the unique root by the derivative at zero.
    g,_ = derivatives(0.,x,a,f,y)
    left,right = sorted((0.,-g/22.))
    b = 0.
    for _ in range(80):
        g,h = derivatives(b,x,a,f,y)
        if abs(g)<1.e-11:
            break
        if g>0:
            right = b
        else:
            left = b
        trial = b-g/h
        b = trial if left<trial<right else (left+right)/2.
    norm = abs(derivatives(b,x,a,f,y)[0])
    if not np.isfinite(norm) or norm>1.e-9:
        raise ArithmeticError(norm)
    return b,norm


def estimate(archive,names,cut):
    params,record = {},[]
    for i,t in enumerate(names):
        x,f,y,tp = [np.concatenate(a) for a in zip(*(block[i] for block in archive))]
        if np.any(tp>=cut) or np.any(np.isnat(tp)):
            raise ValueError('immature')
        for rule,(k,a) in SPECS.items():
            w,g = fit(x[:,k],a,f,y)
            params[i,rule] = w
            record.append(dict(ticker=t,rule=rule,n=len(y),nonzero=np.count_nonzero(x[:,k]),
                last=str(tp.max()) if len(y) else '',norm=g,beta=w))
    return params,record


def apply(f,z,a):
    if a is None:
        return f*np.exp(z[:,None])
    result = f.copy()
    active = z!=0
    data = f[active]
    result[active] = data.sum(axis=1,keepdims=True)*normalized(data,z[active,None]*a)
    np.testing.assert_allclose(result.sum(axis=1),f.sum(axis=1),rtol=1.e-10,atol=1.e-14)
    return result


def issue(x,f,params):
    curves = {}
    for key,(k,a) in SPECS.items():
        w = np.array([params[i,key] for i in range(17)])
        z = x[:,:,k]*w
        curves[key] = apply(f.reshape(-1,23),z.ravel(),a).reshape(f.shape)
        if key=='M':
            m = np.exp(z)
        if not np.all(np.isfinite(curves[key])&(curves[key]>0.)):
            raise ValueError('forecast')
    curves['MS'] = m[:,:,None]*curves['S']
    curves['MC'] = m[:,:,None]*curves['C']
    return curves


def effect(y,pred):
    ok = y>0.
    r = np.where(ok,y/pred['XP'],0.)
    w = ok/(17.*ok.sum(axis=0))
    def gain(f):
        return r*(1.-1./f)-np.log(f)
    m = pred['M']/pred['XP']
    for signal in ('S','C'):
        n = pred[signal]/pred['XP']
        both = gain(pred['M'+signal]/pred['XP'])
        interaction = -r*(1./m-1.)*(1./n-1.)
        np.testing.assert_allclose(both,gain(m)+gain(n)+interaction,rtol=1.e-10,atol=1.e-11)
        yield dict(signal=signal,joint=(w*both).sum(),interaction=(w*interaction).sum())
