"""K582. Synchronous ranks on each stock's previous trading day."""
from functools import partial,lru_cache
from math import fsum
import subprocess
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import krug564_566 as runner, tail574
from .krug564_566 import ROOT, KEY, K, EXTRA, day, mass, audit, warmup, execute
from .round_batch import guard

SPEC = sys.modules[__name__]
fit = partial(runner.fit,spec=SPEC)
adjust = partial(runner.adjust,spec=SPEC)
all_forecasts = True
X = dict(zip(K,['down_joint','down_away','activity_joint']))
OK = dict.fromkeys(K,'ranks_ready')
FIELDS = [*X.values(),'joint_signed','ranks_ready']
FEATURES = [*mass.FEATURES,*FIELDS]


def preflight():
    runner.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_tail574.py','tests/gl3v_gibrid/test_ranks579.py'],check=True)


def rank_parts(changes,valid):
    q = np.rint(1.e8*np.abs(changes))
    ranks = rankdata(np.where(valid[:,None,:],q,np.inf),axis=-1,method='average')
    ranks = np.where(valid[:,None,:] & (q>0.),2.*ranks,0.).astype(np.int64)
    return ranks*(changes<0.),ranks*(changes>0.)


def centered(a,b,n):
    other = b.sum(1,keepdims=True)-b
    return n[:,None]*(a*other).sum(2)-a.sum(2)*other.sum(2)


def phase(changes,valid):
    lower,upper = rank_parts(changes,valid)
    n = valid.sum(1)
    unsigned,signed = lower+upper,upper-lower
    return n[:,None,None],np.stack([centered(a,b,n) for a,b in (
        (lower,lower),(lower,upper),(unsigned,unsigned),(signed,signed))],axis=2)


def statistics(cube):
    if (cube.ndim!=3 or cube.shape[1:]!=(17,51) or
            np.isinf(cube).any() or (cube<=0.).any()):
        raise ValueError('grid dimensions or prices')
    ok = np.isfinite(cube).all(1)
    valid = ok[:,1:] & ok[:,:-1]
    changes = np.log(cube[:,:,1:]/cube[:,:,:-1])
    n,u = phase(changes[:,:,:25],valid[:,:25])
    r,v = phase(changes[:,:,25:],valid[:,25:])
    good = ((n>=2)&(r>=2))
    out = np.empty((len(cube),17,5))
    out[:,:,:4] = np.where(good,r*u+n*v>0,np.nan)
    out[:,:,4:] = good
    return out


def grid(bars):
    dates = pd.DatetimeIndex([])
    cols = {}
    if len(bars)!=17:
        raise ValueError('universe')
    for ticker,g in sorted(bars.items()):
        ts = g.timestamp
        if ts.isna().any() or ts.duplicated().any() or not ts.is_monotonic_increasing:
            raise ValueError('order')
        if not (np.isfinite(g.close)&g.close.gt(0.)).all():
            raise ValueError('prices')
        dates = dates.union(pd.DatetimeIndex(ts.dt.normalize().unique()))
        cols[ticker] = g.set_index('timestamp').close
    clock = pd.timedelta_range('10h',periods=51,freq='10min')
    times = (dates.to_numpy()[:,None]+clock.to_numpy()).ravel()
    cube = np.stack([c.reindex(times).to_numpy().reshape(-1,51) for c in cols.values()],axis=1)
    ix = pd.MultiIndex.from_product([dates,cols.keys()],names=['date','ticker'])
    return pd.DataFrame(statistics(cube).reshape(-1,5),index=ix,columns=FIELDS)


def lag(x,daily):
    u = x.groupby('ticker').date.shift()
    if x.duplicated(KEY).any() or not (u.isna()|u.lt(x.date)).all():
        raise ValueError('order')
    ix = pd.MultiIndex.from_arrays([u,x.ticker],names=['date','ticker'])
    f = daily.reindex(ix).set_axis(x.index)
    f['ranks_ready'] = f.ranks_ready.fillna(0.)
    return f


@lru_cache(None)
def daily(end):
    x,z,_ = mass.prepare(end)
    refs = pd.read_csv(audit.OUT/'sources.csv').set_index(['end','ticker'])
    bars = {t:audit.read(t,end) for t in x.ticker.unique()}
    if any(audit.digest(b)!=refs.loc[(end,t),'sha256'] for t,b in bars.items()):
        raise ValueError('A558 changed')
    return grid(bars)


@lru_cache(None)
def prepare(end):
    x,z,_ = mass.prepare(end)
    x = x.join(lag(x,daily(end)),validate='one_to_one')
    z = z.merge(x[KEY+FIELDS],on=KEY,how='left',validate='many_to_one')
    return x,z,None


def nested(r,t,x):
    m,parent = tail574.contrast(r,t)
    w = np.ones(4)
    for a in range(2):
        j = t==a
        total = fsum(r[j])
        if total>0 and x[j].any() and not x[j].all():
            _,w[2*a:2*a+2] = tail574.contrast(r[j]/(total/j.sum()),x[j])
    base = np.repeat(parent,2)
    if not m:
        base[:] = 1.
    return m,dict(P=base*w,T=base,V=np.full(4,m or 1.))


def profile(g,k,w,z,level):
    r = g.y.to_numpy()/(g.B.to_numpy()*level)
    t,x = g[['joint_signed',X[k]]].to_numpy().T
    if not np.isin([t,x],[0.,1.]).all():
        raise ValueError('binary flags')
    t,x = t.astype(int),x.astype(int)
    m,mults = nested(r,t,x)
    count = np.bincount(2*t+x,minlength=4)
    out = {}
    for tag,p in mults.items():
        if not (np.isfinite(p)&(p>0.)).all():
            raise ArithmeticError('multiplier')
        slope = .5*((p[1]-p[0])+(p[3]-p[2]))
        out[k,tag] = None,np.r_[count,m,p,slope],0.,0.
    return out


def sign(s,k):
    b = s[3][k,'P'][1][-1]
    return b,0 if abs(b)<=1.e-12 else int(np.sign(b))


def forecast(g,s,k,label):
    i = (2*g.joint_signed+g[X[k]]).to_numpy(dtype=int)
    p = s[3][k,label][1][5+i]
    return g.B.to_numpy()*(s[0]+s[1])*p,0,float(np.abs(np.log(p)).max())


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(579,check or all_cuts,579)
    preflight()
    if all_cuts:
        decision = ROOT/'early_579/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_579').mkdir(exist_ok=True)
        day.save(ROOT/'deep_579/COEF.csv',runner.coefficients(True,579,trained).to_csv(index=False),check)
    else:
        runner.early(check,579,trained,prepare,SPEC)
