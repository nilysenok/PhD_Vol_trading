"""K581. Calendar halves and interest-rate price update opportunities."""
from functools import partial,lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd

from . import krug564_566 as runner, triad575 as tri
from .krug564_566 import KEY, day, ROOT, K, EXTRA, mass
from .triad575 import markets, lag, profile, forecast, OK
from .round_batch import guard

SPEC = sys.modules[__name__]
fit = partial(runner.fit,spec=SPEC)
adjust = partial(runner.adjust,spec=SPEC)
all_forecasts = True
# Reuse the six binary input slots of K578. Mirror slots now hold the same
# unstratified control. The three direct slots are within, late and update.
FIELDS = tri.FIELDS
FEATURES = tri.FEATURES


def statistics(valid,d,a,updated):
    if valid.ndim!=2 or valid.shape[1]!=50 or any(
            x.shape!=valid.shape or x.dtype!=np.bool_ for x in (valid,d,a,updated)):
        raise ValueError('grid shape')
    def term(mask):
        n = mask.sum(1)
        u = n*(mask&d&a).sum(1)-(mask&d).sum(1)*(mask&a).sum(1)
        return n,u
    first = np.arange(50)<25
    n,u = term(valid & first)
    r,v = term(valid & ~first)
    ok = (n>0)&(r>0)&(valid[:,1:]&valid[:,:-1]).any(1)
    control = term(valid)[1]
    result = np.column_stack((u*r+v*n,v*n*n-u*r*r,term(valid&updated)[1],
                              control,control,control))
    flags = np.column_stack((result>0,ok)).astype(float)
    flags[~ok,:6] = np.nan
    return flags


def indicators(cube):
    if (cube.ndim!=3 or cube.shape[0]!=3 or cube.shape[2]!=51
            or np.isinf(cube).any() or (cube<=0.).any()):
        raise ValueError('bad prices')
    ok = np.isfinite(cube).all(0)
    c,b,a = np.diff(cube,axis=2)
    return statistics(ok[:,1:]&ok[:,:-1], (c>0)&(b<0), a<0, b!=0)


def signals(grids):
    days = pd.DatetimeIndex([])
    for g in grids.values():
        if not g.index.is_unique or not g.index.is_monotonic_increasing or list(g)!=list(range(51)):
            raise ValueError('grid keys')
        days = days.union(g.index)
    cube = np.stack([grids[name].reindex(days).to_numpy(float) for name in markets.NAMES])
    return pd.DataFrame(indicators(cube),index=days,columns=FIELDS)


def preflight():
    tri.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_phase578.py'],check=True)


@lru_cache(None)
def prepare(end):
    x,z,_ = mass.prepare(end)
    feature = lag(x,signals(markets.grid(end)))
    x = x.join(feature,validate='one_to_one')
    z = z.merge(x[KEY+FIELDS],on=KEY,how='left',validate='many_to_one')
    return x,z,None


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(576,check or all_cuts,578)
    preflight()
    if all_cuts:
        decision = ROOT/'early_578/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_578').mkdir(exist_ok=True)
        day.save(ROOT/'deep_578/COEF.csv',runner.coefficients(True,578,trained).to_csv(index=False),check)
    else:
        runner.early(check,578,trained,prepare,SPEC)
