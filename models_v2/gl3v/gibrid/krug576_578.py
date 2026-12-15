"""K579. Diagnose three additive sources of a difference in mean Y/F."""
from functools import partial,lru_cache
from math import fsum
import sys
import subprocess
import numpy as np
import pandas as pd

from . import krug564_566 as runner, triad575
from .triad575 import prepare, OK, FEATURES, EXTRA
from .krug564_566 import ROOT, K, day, warmup, execute
from .round_batch import guard

SPEC = sys.modules[__name__]
fit = partial(runner.fit,spec=SPEC)
adjust = partial(runner.adjust,spec=SPEC)
all_forecasts = True


def preflight():
    triad575.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_cov576.py'],check=True)


def mean(a):
    return float(a[0]) if np.all(a==a[0]) else fsum(a)/len(a)


def decompose(y,f,x):
    if (not len(x) or x.shape!=y.shape or f.shape!=y.shape or y.ndim!=1
            or not np.isin(x,[0,1]).all() or not (np.isfinite(y)&np.isfinite(f)&(y>=0)&(f>0)).all()):
        raise ValueError('bad moments')
    w = 1./f
    r = y/f
    mu,nu,m = mean(y),mean(w),mean(r)
    a,d = y-mu,w-nu
    g = x==1
    n1 = int(g.sum())
    n0 = len(y)-n1
    weight = n0*n1/(n0*n1+22*len(x))
    deltas = np.zeros(4)
    if n0 and n1:
        for i,z in enumerate((nu*a,mu*d,a*d,r)):
            deltas[i] = mean(z[g])-mean(z[~g])
    if abs(fsum(deltas[:3])-deltas[3])>1.e-11*max(1.,max(abs(deltas))):
        raise ArithmeticError('interaction')
    return np.r_[n0,n1,mu,nu,m,deltas,weight,n1/len(x)]


def effect(p,channel):
    m,weight,share = p[4],p[9],p[10]
    diff = 0. if channel is None else p[channel+5]
    t = weight*diff*(np.arange(2)-share)
    b = max(abs(t))
    lam = m/(2*b) if channel in (0,1,2) and b>m/2 and m>0. else 1.
    value = m+lam*t if m else np.ones(2)
    if not (np.isfinite(value)&(value>0)).all():
        raise ValueError('invalid factor')
    return np.r_[p,t,lam,value,value[1]-value[0]]


def profile(g,k,w,z,level):
    if k!=5:
        return {}
    p = decompose(g.y.to_numpy(),g.B.to_numpy()*level,g.tri_joint.to_numpy())
    return {(i,tag):(None,effect(p,j),0.,0.) for c,i in enumerate(K)
            for tag,j in [('P',c),('V',None),('T',3)]}


def forecast(g,s,k,label):
    p = s[3][k,label][1][14+g.tri_joint.to_numpy(dtype=int)]
    return g.B.to_numpy()*(s[0]+s[1])*p,0,float(np.abs(np.log(p)).max())


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def verify_control():
    a,b = (pd.read_csv(ROOT/f'early_{i}/validation.csv',float_precision='round_trip') for i in [575,576])
    merged = b.merge(a[a.k==5],on=['branch','block','h'],validate='m:1',how='left')
    if len(merged)!=162:
        raise ValueError('rows')
    np.testing.assert_allclose(merged.diagonal_x,merged.model_y,atol=1.e-12,rtol=0.)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(576,check or all_cuts,576)
    preflight()
    if all_cuts:
        decision = ROOT/'early_576/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_576').mkdir(exist_ok=True)
        day.save(ROOT/'deep_576/COEF.csv',runner.coefficients(True,576,trained).to_csv(index=False),check)
    else:
        runner.early(check,576,trained,prepare,SPEC)
        verify_control()
