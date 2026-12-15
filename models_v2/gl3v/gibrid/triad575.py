"""K578. Signed tri-market impulses on common observed adjacent intervals."""
from functools import partial,lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from . import krug564_566 as runner, tail574, markets573 as markets
from .krug564_566 import KEY, day, ROOT, K, EXTRA, mass
from .round_batch import guard

SPEC = sys.modules[__name__]
fit = partial(runner.fit,spec=SPEC)
adjust = partial(runner.adjust,spec=SPEC)
all_forecasts = True
X = dict(zip(K,['tri_joint','tri_lead','tri_repeat']))
T = {k:'mirror_'+v for k,v in X.items()}
OK = dict.fromkeys(K,'sync_ready')
FLAGS = [*X.values(),*T.values()]
FIELDS = [*FLAGS,'sync_ready']
FEATURES = [*mass.FEATURES,*FIELDS]


def preflight():
    tail574.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_markets573.py','tests/gl3v_gibrid/test_triad575.py'],check=True)


def statistics(valid,marks):
    """Integer numerators. Invalid slots are retained in the edge calculation."""
    if marks.shape!=(3,*valid.shape) or valid.ndim!=2:
        raise ValueError('common grid')
    adj = valid[:,1:] & valid[:,:-1]
    n = valid.sum(1)
    e = adj.sum(1)
    c,b,a = marks & valid
    d = c & b
    s = d & a
    m = s.sum(1)
    joint = n*m-d.sum(1)*a.sum(1)
    lead = (adj & d[:,:-1] & a[:,1:]).sum(1)-(adj & a[:,:-1] & d[:,1:]).sum(1)
    repeat = n*(n-1)*(adj & s[:,:-1] & s[:,1:]).sum(1)-e*m*(m-1)
    return e,np.column_stack((joint,lead,repeat))


def indicators(cube):
    if (cube.ndim!=3 or cube.shape[0]!=3 or np.isinf(cube).any() or (cube<=0.).any()):
        raise ValueError('bad prices')
    ok = np.isfinite(cube).all(0)
    valid = ok[:,1:] & ok[:,:-1]
    changes = np.diff(cube,axis=2)*np.array([1,-1,-1])[:,None,None]
    edges,p = statistics(valid,changes>0)
    _,t = statistics(valid,changes<0)
    result = np.column_stack((p>0,t>0,edges>0)).astype(float)
    result[edges==0,:-1] = np.nan
    return result


def signals(grids):
    days = pd.DatetimeIndex([])
    for g in grids.values():
        if not g.index.is_unique or not g.index.is_monotonic_increasing or list(g)!=list(range(51)):
            raise ValueError('grid keys')
        days = days.union(g.index)
    cube = np.stack([grids[name].reindex(days).to_numpy(float) for name in markets.NAMES])
    return pd.DataFrame(indicators(cube),index=days,columns=FIELDS)


def lag(x,daily):
    if x.duplicated(KEY).any() or not daily.index.is_unique:
        raise ValueError('keys')
    u = x.groupby('ticker').date.shift()
    if not (u.isna()|u.lt(x.date)).all():
        raise ValueError('lag')
    result = daily.reindex(pd.DatetimeIndex(u)).set_axis(x.index)
    result['sync_ready'] = result.sync_ready.fillna(0.)
    return result


@lru_cache(None)
def prepare(end):
    x,z,_ = mass.prepare(end)
    feature = lag(x,signals(markets.grid(end)))
    x = x.join(feature,validate='one_to_one')
    z = z.merge(x[KEY+FIELDS],on=KEY,how='left',validate='many_to_one')
    return x,z,None


def profile(g,k,w,z,level):
    r = g.y.to_numpy()/(g.B.to_numpy()*level)
    out = {}
    for tag in ('P','T','V'):
        signal = g[T[k] if tag=='T' else X[k]].to_numpy()
        if not np.isin(signal,[0.,1.]).all():
            raise ValueError('unsupported signal')
        i = signal.astype(int)
        mean,p = tail574.contrast(r,i)
        if tag=='V':
            p[:] = mean
        if not r.any():
            p[:] = 1.
        if not (np.isfinite(p)&(p>0.)).all():
            raise ArithmeticError('calibration')
        out[k,tag] = None,np.r_[np.bincount(i,minlength=2),mean,p,p[1]-p[0]],0.,0.
    return out


def forecast(g,s,k,label):
    signal = g[T[k] if label=='T' else X[k]].to_numpy(dtype=int)
    p = s[3][k,label][1][3+signal]
    return g.B.to_numpy()*(s[0]+s[1])*p,0,float(np.abs(np.log(p)).max())


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(573,check or all_cuts,575)
    preflight()
    if all_cuts:
        decision = ROOT/'early_575/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_575').mkdir(exist_ok=True)
        day.save(ROOT/'deep_575/COEF.csv',runner.coefficients(True,575,trained).to_csv(index=False),check)
    else:
        runner.early(check,575,trained,prepare,SPEC)
