"""K577. Balanced contrasts of exceedance rate, conditional excess and capped RV."""
from functools import partial, lru_cache
from math import fsum
import subprocess
import sys
import numpy as np
import pandas as pd

from . import krug564_566 as runner, krug573_575 as prev
from .krug573_575 import ROOT, K, FEATURES, OK, prepare, day
from .round_batch import guard

SPEC = sys.modules[__name__]
fit = partial(runner.fit,spec=SPEC)
adjust = partial(runner.adjust,spec=SPEC)
EXTRA = (*prev.EXTRA,'calibration.csv')
all_forecasts = True


def preflight():
    prev.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_tail574.py'],check=True)


def contrast(v,x):
    if not len(v):
        return 0.,np.zeros(2)
    mean = fsum(v)/len(v)
    n = np.bincount(x,minlength=2)
    if not n.all():
        return mean,np.full(2,mean)
    product = n[0]*n[1]
    weight = product/(product+22*len(v))
    raw = np.array([fsum(v[x==i])/n[i] for i in range(2)])
    return mean,mean+weight*(raw-mean)


def threshold(y,scale):
    rank = (9*len(y)+9)//10 - 1
    u = np.partition(y,rank)[rank]
    return u if u>0 else np.median(scale)


def table(y,x,scale,f,fixed):
    if not (np.isin(x,[0,1]).all() and (np.isfinite(y)&(y>=0)).all()
            and (np.isfinite(scale)&(scale>0)&np.isfinite(f)&(f>0)).all()):
        raise ValueError('inputs')
    u = threshold(y,scale) if fixed else scale
    high = y>u
    c,body = contrast(np.minimum(y,u)/f,x)
    q,rate = contrast(high.astype(float),x)
    e,severity = contrast(((y-u)/f)[high],x[high])
    r,direct = contrast(y/f,x)
    np.testing.assert_allclose(c+q*e,r,rtol=1.e-12,atol=1.e-15)
    values = {5:c+rate*e,22:c+q*severity,63:body+q*e,0:direct}
    if not y.any():
        values = {k:np.ones(2) for k in values}
    if any(not (np.isfinite(p)&(p>0)).all() for p in values.values()):
        raise ArithmeticError('nonpositive')
    common = np.r_[u if fixed else 0.,np.bincount(x,minlength=2),
                   np.bincount(x[high],minlength=2),c,q,e,rate,severity,body]
    return {k:np.r_[common,p,p[1]-p[0]] for k,p in values.items()}


def profile(g,k,w,z,level):
    if k!=5:
        return {}
    y,x,scale = g.y.to_numpy(),g.wide.to_numpy(dtype=int),g.B.to_numpy()
    a,b = (table(y,x,scale,scale*level,fixed) for fixed in (True,False))
    return {(i,tag):(None,p,0.,0.) for i in K
            for tag,p in [('P',a[i]),('V',a[0]),('T',b[i])]}


def forecast(g,s,k,label):
    p = s[3][k,label][1][14+g.wide.to_numpy(dtype=int)]
    return g.B.to_numpy()*(s[0]+s[1])*p,0,float(np.abs(np.log(p)).max())


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def score(g,params,h):
    parts = []
    for t,b in g.groupby('ticker'):
        if (h,t) not in params:
            continue
        _,s = params[h,t][-1]
        if s is None or (5,'P') not in s[3]:
            continue
        beta = s[3][5,'P'][1]
        data = b[b.date.ge(runner.START)&b.B.notna()&b.month_ready.eq(1)]
        x = data.wide.to_numpy(dtype=int)
        parts.append(np.column_stack((data.y.to_numpy()>beta[0],
                      beta[8+x],np.full(len(data),beta[6]))))
    if not parts or not sum(map(len,parts)):
        return [dict(k=k,n=0,high=0,p=np.nan,q=np.nan,brier=np.nan,brier_t=np.nan) for k in K]
    flag,rate,q = np.vstack(parts).T
    return [dict(k=k,n=len(flag),high=int(flag.sum()),p=p.mean(),q=q.mean(),
                 brier=((flag-p)**2).mean(),brier_t=((flag-q)**2).mean())
            for k,p in ((5,rate),(22,q),(63,q))]


def calibration():
    rows = []
    for branch in ('full','T2019'):
        year = day.VAL[branch]
        end = f'{year}-12-31'
        pairs = prepare(end)[1]
        blocks = list(pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'))+[pd.Period(str(year),freq='Y')]
        for block in blocks:
            params = trained(end,block.start_time)[1]
            cut = pairs[pairs.date.ge(block.start_time)&pairs.tp.le(block.end_time)]
            for h,g in cut.groupby('h'):
                rows.extend(dict(branch=branch,block=str(block),h=h,**row) for row in score(g,params,h))
    return pd.DataFrame(rows)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(573,check or all_cuts,574)
    preflight()
    if all_cuts:
        decision = ROOT/'early_574/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_574').mkdir(exist_ok=True)
        day.save(ROOT/'deep_574/COEF.csv',runner.coefficients(True,574,trained).to_csv(index=False),check)
    else:
        runner.early(check,574,trained,prepare,SPEC)
        day.save(ROOT/'early_574/calibration.csv',calibration().to_csv(index=False),check)
