"""K580. Common target dates with predetermined cross-sectional exposures."""
from functools import partial,lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd

from . import krug564_566 as runner, krug576_578 as prev, triad575 as tri
from .krug564_566 import ROOT, KEY, K, day, mass, EXTRA, START
from .triad575 import statistics, markets, lag, FEATURES, OK
from .round_batch import guard

SPEC = sys.modules[__name__]
adjust = partial(runner.adjust,spec=SPEC)
all_forecasts = True
FUND = ['debt_fx','equity','coverage']
ADD = ['origin','sync_ready','tri_joint',*FUND]


def preflight():
    prev.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_load577.py'],check=True)


def daily(g):
    stats = tri.signals(g)
    grid = np.stack([g[k].reindex(stats.index).to_numpy(float) for k in markets.NAMES])
    present = np.isfinite(grid).all(0)
    valid = present[:,1:] & present[:,:-1]
    c,b,a = (np.diff(grid,axis=2)*np.array([1,-1,-1])[:,None,None]>0.) & valid
    n = valid.sum(1)
    stats[FUND] = np.column_stack(((c&b).sum(1)/np.maximum(1,n),
                                   a.sum(1)/np.maximum(1,n),n/50.))
    stats.loc[stats.sync_ready.eq(0.),FUND] = np.nan
    return stats


@lru_cache(None)
def prepare(end):
    x,z,_ = mass.prepare(end)
    days = daily(markets.grid(end))
    x = x.join(lag(x,days),validate='one_to_one')
    x['origin'] = x.groupby('ticker').date.shift()
    z = z.merge(x[KEY+ADD],on=KEY,how='left',validate='many_to_one')
    return x,z,None


def rectangle(frame):
    g = frame.loc[frame.sync_ready.eq(1.)].sort_values(['tp','ticker'])
    if g.duplicated(['tp','ticker']).any() or g.origin.isna().any():
        raise ValueError('duplicate or missing date')
    if not ((g.origin<g.date)&(g.date<g.tp)).all():
        raise ValueError('origin')
    counts = g.groupby('tp')[['ticker','origin','date']].nunique()
    v = counts.index[(counts.ticker==17)&(counts.origin==1)&(counts.date==1)]
    rect = g[g.tp.isin(v)]
    if not np.isfinite(rect[['tri_joint',*FUND]]).all(axis=None):
        raise ValueError('inputs')
    if (rect.groupby('tp')[['tri_joint',*FUND]].nunique()>1).any(axis=None):
        raise ValueError('unequal signals')
    split = len(v)//2
    before = rect[rect.tp.isin(v[:split])]
    after = rect[rect.origin>v[split-1]] if split else rect.iloc[:0]
    return len(v),before,after


def centered(z):
    return z-z.mean(axis=0)


def scaled(z):
    mu = z.mean(0)
    return np.divide(z,mu,out=np.zeros_like(z,dtype=float),where=mu>0.)


def exposure(y,j,factors):
    if not (y.shape==j.shape==(len(factors),17) and (y>=j).all() and (j>=0).all()):
        raise ValueError('exposure inputs')
    c = centered(scaled(y-j))
    market = (c.sum(1,keepdims=True)-c)/16.
    beta = (c*market).sum(0)/(22.+(market*market).sum(0))
    h = (j>0.).astype(int)
    peers = h.sum(1,keepdims=True)-h
    high = peers>np.median(peers,axis=0)
    n1 = high.sum(0)
    n0 = len(y)-n1
    gamma = ((h*high).sum(0)*n0-(h*~high).sum(0)*n1)/(n0*n1+22.*len(y))
    w = centered(factors)
    gram = np.einsum('ni,nj->ij',w,w)+22.*np.eye(3)
    rhs = np.einsum('ni,nj->ij',w,centered(scaled(y)))
    funding = np.linalg.solve(gram,rhs)[0]
    return dict(zip(K,(beta,gamma,funding)))


def normalized(e):
    dif = centered(e)
    size = abs(dif).max()
    return dif/size if size>1.e-12 else np.zeros_like(e)


def effects(e,delta,n0,n1):
    p = n1/(n0+n1)
    q = n0*n1/(n0+n1)
    z = normalized(e)
    d = centered(delta)
    b = q*(z*d).mean()/(22.+q*(z*z).mean())
    return z,b,dict(P=b*z,T=q*d/(22.+q),V=np.zeros(17))


def limited(slope,p):
    bound = max(p,1.-p)*abs(slope).max()
    lam = .5/bound if bound>.5 else 1.
    first,second = 1.-lam*p*slope,1.+lam*(1.-p)*slope
    return lam,first,second


def coefficients(frame,enabled):
    total,early,late = rectangle(frame)
    a,n = len(early)//17,len(late)//17
    x = late.tri_joint.to_numpy()[::17].astype(bool)
    n1 = int(x.sum())
    n0 = n-n1
    zero = np.zeros(17)
    if a<22 or n<22 or not enabled:
        values = np.tile(np.r_[total,a,n,n0,n1,np.zeros(8),1.,1.,1.,0.],(17,1))
        return {(k,tag):values for k in K for tag in ('P','T','V')}
    def panel(g,key):
        return g[key].to_numpy().reshape(-1,17)
    exp = exposure(panel(early,'y'),panel(early,'jump'),early[FUND].to_numpy()[::17])
    level = (22.+(panel(early,'y')/panel(early,'B')).sum(0))/(a+22.)
    r = (panel(late,'y')/panel(late,'B'))/level
    delta = r[x].mean(0)-r[~x].mean(0) if n0 and n1 else zero
    p = n1/n
    result = {}
    for k,e in exp.items():
        z,b,channels = effects(e,delta,n0,n1)
        for tag,t in channels.items():
            lam,v0,v1 = limited(t,p)
            cols = np.broadcast_arrays(total,a,n,n0,n1,p,level,e,z,delta,delta.mean(),b,t,lam,v0,v1,v1-v0)
            result[k,tag] = np.column_stack(cols)
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ArithmeticError('coefficients')
    return result


def profile(g,k,w,z,level):
    return {}


def fit(data,cut):
    stat,result = runner.fit(data,cut,SPEC)
    for h,block in runner.mem.mature(data,cut).groupby('h'):
        frame = block[block.date.ge(START)]
        names = sorted(block.ticker.unique())
        params = [result[h,t][-1][1] for t in names]
        enabled = len(names)==17 and all(s and s[0]>0 and s[2][5]>=22 for s in params)
        coefs = coefficients(frame,enabled)
        for i,s in enumerate(params):
            if s and s[0]>0 and s[2][5]>=22:
                s[3].update({k:(None,v[i],0.,0.) for k,v in coefs.items()})
    return stat,result


forecast = prev.forecast


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)

if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(576,check or all_cuts,577)
    preflight()
    if all_cuts:
        decision = ROOT/'early_577/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_577').mkdir(exist_ok=True)
        day.save(ROOT/'deep_577/COEF.csv',runner.coefficients(True,577,trained).to_csv(index=False),check)
    else:
        runner.early(check,577,trained,prepare,SPEC)
