"""K576. Forecast on the RV scale in cells fixed before each prediction block."""
from functools import partial, lru_cache
from math import fsum
import subprocess
import sys

import numpy as np
import pandas as pd

from . import krug564_566 as runner
from .krug564_566 import ROOT, KEY, K, EXTRA, day, mass, warmup, execute
from .round_batch import guard

SPEC = sys.modules[__name__]
fit = partial(runner.fit, spec=SPEC)
adjust = partial(runner.adjust, spec=SPEC)
all_forecasts = True
X = {5:'wide', 22:'twins', 63:'late_excess'}
OK = dict.fromkeys(K, 'month_ready')
FIELDS = [*X.values(), 'month_ready']
FEATURES = [*mass.FEATURES, *FIELDS]


def preflight():
    runner.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_level573.py'], check=True)


def paths(r, j):
    if (r.ndim != 2 or r.shape[1]!=22 or j.shape!=r.shape or
            not (np.isfinite(r)&(r>0)&(j>=0)&(j<=r)).all()):
        raise ValueError('bad RV history')
    wide = (r[:,11:]>r[:,:11]).sum(axis=1)>=6
    top = np.argsort(-r, axis=1, kind='stable')[:,:2]
    twins = abs(top[:,0]-top[:,1])==1
    time = np.arange(1.,23.)
    c = r-j
    cross = (j*time).sum(1)*c.sum(1)-(c*time).sum(1)*j.sum(1)
    late = cross>22.e-12*r.sum(1)**2
    return np.column_stack((wide,twins,late))


def lag(x, raw):
    pd.testing.assert_frame_equal(x[KEY+['rv']], raw[KEY+['rv']], check_exact=True)
    out = pd.DataFrame(np.nan, index=x.index, columns=FIELDS)
    for _,g in x.groupby('ticker'):
        if not g.date.is_monotonic_increasing or g.date.duplicated().any():
            raise ValueError('calendar')
        pos = np.flatnonzero(g.B.notna())
        if not len(pos):
            continue
        if pos.min()<22:
            raise ValueError('short window')
        ix = pos[:,None]+np.arange(-22,0)
        if g.broken.to_numpy()[ix].any():
            raise ValueError('broken window')
        r = g.rv.to_numpy()[ix]
        j = raw.jump.loc[g.index].to_numpy()[ix]
        np.testing.assert_allclose(r.mean(1),g.B.to_numpy()[pos],rtol=1.e-10,atol=1.e-14)
        out.loc[g.index[pos],FIELDS[:-1]] = paths(r,j).astype(float)
        out.loc[g.index[pos],'month_ready'] = 1.
    return out


@lru_cache(None)
def prepare(end):
    x,z,_ = mass.prepare(end)
    flags = lag(x, mass.audit.matrix(end))
    x = x.join(flags,validate='one_to_one')
    z = z.merge(x[KEY+FIELDS],on=KEY,how='left',validate='many_to_one')
    return x,z,None


def shrink(v,group,center):
    subset = v[group]
    return (fsum(subset)+22*center)/(len(subset)+22) if len(subset) else center


def cells(v,a,b,prior):
    root = (fsum(v)+22*prior)/(len(v)+22)
    parent = [shrink(v,a==i,root) for i in range(2)]
    child = [shrink(v,b==i,parent[i//2]) for i in range(4)]
    return np.array(child),np.repeat(parent,2)


def profile(g,k,w,z,level):
    scale = g.B.to_numpy()
    f = level*scale
    y = g.y.to_numpy()
    median = np.median(scale)
    a = (scale>median).astype(int)
    b = 2*a+g[X[k]].to_numpy(dtype=int)
    count = np.bincount(b,minlength=4)
    point,control = cells(y,a,b,fsum(f)/len(f))
    ratio,_ = cells(y/f,a,b,1.)
    result = {}
    for name,p in [('P',point),('T',ratio),('V',control)]:
        contrast = ((p[1]-p[0])+(p[3]-p[2]))*.5
        result[k,name] = None,np.r_[median,count,p,contrast],0.,0.
    return result


def forecast(g,s,k,label):
    coef = s[3][k,label][1]
    b = 2*(g.B.to_numpy()>coef[0]).astype(int)+g[X[k]].to_numpy(dtype=int)
    f = g.B.to_numpy()*(s[0]+s[1])
    v = coef[5+b]
    if label=='T':
        v = f*v
    if not (np.isfinite(v)&(v>0)).all():
        raise ValueError('invalid level')
    return v,0,float(np.abs(np.log(v/f)).max())


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(573,check or all_cuts,573)
    preflight()
    if all_cuts:
        decision = ROOT/'early_573/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_573').mkdir(exist_ok=True)
        day.save(ROOT/'deep_573/COEF.csv',runner.coefficients(True,573,trained).to_csv(index=False),check)
    else:
        runner.early(check,573,trained,prepare,SPEC)
