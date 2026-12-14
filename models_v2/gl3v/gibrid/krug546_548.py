"""K549. Compare reversed calibration, joint QLIKE and phase/age margins."""
import sys
import subprocess
import numpy as np
import pandas as pd

from . import mix545 as mix
from .mix545 import prepare,FEATURES,day,spell,edge,K,ROOT
from .krug531_533 import warmup,execute


def preflight():
    mix.scale.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_order546.py',
                    'tests/gl3v_gibrid/test_shift547.py','tests/gl3v_gibrid/test_cov548.py'],check=True)


def product(x,b):
    return np.einsum('ij,j->i',x,b)


def derivatives(x,r,b,weight=1.):
    level = weight*r*np.exp(-product(x,b))
    return np.einsum('ij,i->j',x,weight-level)+22*b, np.einsum('ni,nj,n->ij',x,x,level)+22*np.eye(len(b)), level


def residual(b,g):
    return np.max(np.abs(b-np.clip(b-g,-1.,1.)))


def change(x,level,b,d,weight=1.):
    step = product(x,d)
    return (level*np.expm1(-step)+weight*step).sum()+11*(d@(2*b+d))


def joint(x,r,weight=1.,target=1.e-11):
    b = np.zeros(x.shape[1])
    if len(r)<22:
        return b,0.
    if not (np.isfinite(x).all() and np.isfinite(r).all() and (r>=0).all()):
        raise ValueError('invalid QLIKE arguments')
    for _ in range(120):
        g,H,level = derivatives(x,r,b,weight)
        pg = residual(b,g)
        if pg<=target:
            return b,pg
        free = ~(((b==1.)&(g<0))|((b==-1.)&(g>0)))
        d = np.zeros_like(b)
        while free.any():
            d[free] = np.linalg.solve(H[np.ix_(free,free)],-g[free])
            leaving = free&(((b==1.)&(d>0))|((b==-1.)&(d<0)))
            if not leaving.any():
                break
            free[leaving] = False
            d[leaving] = 0.
        # Test differences, never subtract two rounded sums of costs.
        for proposal in (d,-g/np.linalg.norm(H,ord=np.inf)):
            step = 1.
            for _ in range(45):
                trial = np.clip(b+step*proposal,-1.,1.)
                delta = trial-b
                slope = delta@g
                if slope<0 and change(x,level,b,delta,weight)<=.0001*slope:
                    break
                step *= .5
            else:
                continue
            b = trial
            break
        else:
            if pg<=1.e-9:
                return b,pg
            raise ArithmeticError(('joint line search',pg))
    pg = residual(b,derivatives(x,r,b,weight)[0])
    if pg<=1.e-9:
        return b,pg
    raise ArithmeticError(('joint convergence',pg))


def margins(w):
    a,b,c,d,market = w.T
    return np.column_stack((a+b-c-d,a-b+c-d,market))


def stats(w):
    return [(x.mean() if len(x) else 0.,x.std() if len(x) and np.ptp(x) else 0.) for x in w.T]


def transform(w,params):
    return np.column_stack([mix.relative(x,*p) for x,p in zip(w.T,params)])


def sequential(x,y,order):
    b = np.zeros(x.shape[1])
    u = np.ones(len(y))
    for j in order:
        b[j] = mix.solve(x[:,j],y/u)
        u *= np.exp(x[:,j]*b[j])
    return b


def estimate(w,y):
    norm,reduced = stats(w),stats(margins(w))
    x,z = transform(w,norm),transform(margins(w),reduced)
    direct = sequential(x,y,range(5))
    reverse = sequential(x,y,reversed(range(5)))
    pg = residual(reverse,derivatives(x,y,reverse)[0]) if len(y)>=22 else 0.
    return len(y),norm,reduced,direct,((reverse,pg),joint(x,y),joint(z,y))


def controls(g,h,stat):
    p = spell.base_fit(g,stat) if len(g) else (stat,)
    c = spell.baseline(g,h,*p)[1]
    w = g[edge.COMMON[:3]].to_numpy()
    width = spell.estimate(w[:,:2],w[:,2],g.y.to_numpy()/c)
    d = mix.baseline(g,h,p,width)[1]
    if not (np.isfinite(d)&(d>0)).all():
        raise ValueError('invalid D')
    return p,width,d


def fit(data,cut):
    model = day.fit(data,cut)
    train = data[1]
    train = train[(train.tp<cut)&~train.drop_train]
    if not (train.tp>train.date).all() or train.duplicated(['ticker','h','tp']).any():
        raise ValueError('training calendar')
    result = {}
    for (h,t),g in train.groupby(['h','ticker']):
        p,width,d = controls(g,h,model[h].loc[t,22])
        ok,w,_ = mix.profile(g)
        result[h,t] = p,width,estimate(w,g.y.to_numpy()[ok]/d[ok])
    return model,result


def adjust(q,h,model):
    stat,result = model
    out = pd.DataFrame(index=q.index,columns=[0,'v0',*K,*[f'd{k}' for k in K]],dtype=float)
    rows = []
    for t,g in q.groupby('ticker'):
        ok,w,_ = mix.profile(g)
        if (h,t) in result:
            p,width,params = result[h,t]
        else:
            p = (stat[h].loc[t,22],)
            width = spell.estimate(w[:0,:2],w[:0,0],w[:0,0])
            params = estimate(w[:0],np.zeros(0))
        c,d = mix.baseline(g,h,p,width)
        out.loc[g.index,0] = c
        out.loc[g.index,'v0'] = d
        n,norm,reduced,direct,fits = params
        x,z = transform(w,norm),transform(margins(w),reduced)
        level = np.ones(len(x))
        for j in range(5):
            level *= np.exp(x[:,j]*direct[j])
        u = d.copy()
        u[ok] *= level
        for k,(b,pg) in zip(K,fits):
            v = d.copy()
            v[ok] *= np.exp(product(z if k==63 else x,b))
            out.loc[g.index,k] = v
            out.loc[g.index,f'd{k}'] = u
            rows.append(dict(h=h,ticker=t,k=k,n=n,active=int((abs(b)>=1-1.e-10).sum()),
                available=int(ok.sum()),changed=int((abs(np.log(v[ok]/u[ok]))>1.e-12).sum()),pg=pg))
    return out,rows


if __name__=='__main__':
    check = '--check' in sys.argv
    preflight()
    day.early(546,sys.modules[__name__],check)
    cols = ['branch','block','h','k','n','control','v0','diagonal']
    early = [pd.read_csv(ROOT/f'early_{n}/validation.csv',float_precision='round_trip')[cols]
             for n in (545,546)]
    pd.testing.assert_frame_equal(*early,check_exact=True)
