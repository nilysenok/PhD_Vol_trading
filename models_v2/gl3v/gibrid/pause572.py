"""K575. Transition of a censored pause and disjoint risk contributions."""
from functools import partial,lru_cache
from math import comb
import subprocess
import sys
import numpy as np
import pandas as pd

from . import wait571, reentry568 as runner
from .route568 import history, smooth
from .reentry568 import ROOT, KEY, day, FEATURES, EXTRA, adjust
from .round_batch import guard


def long_pause(m,n,c):
    if not (m>=n>=2 and 0<=c<=m-n):
        raise ValueError('incompatible counts')
    return int(2*comb(m-c,n)<=comb(m,n))


def states(x):
    # All three inputs have already been lagged by one personal date in K574.
    if x.duplicated(KEY).any() or x[KEY].isna().any().any():
        raise ValueError('keys')
    for _,g in x.groupby('ticker'):
        if not g.date.is_monotonic_increasing:
            raise ValueError('order')
    mask = x.cross5_ready.eq(1.)
    a = x.loc[mask,['slots','exits','censor']].to_numpy(float)
    if not np.isfinite(a).all() or not (np.floor(a)==a).all():
        raise ValueError('noninteger counts')
    now = pd.Series(np.nan,index=x.index)
    now.loc[mask] = [long_pause(*row) for row in a.astype(int).tolist()]
    before = now.groupby(x.ticker).shift()
    return (2*now+before).fillna(-1).astype(int)


def labels(z):
    if not (np.isfinite(z[['B','jump','y']]).all(axis=None)
            and z.B.gt(0.).all() and z.jump.between(0.,z.y).all()):
        raise ValueError('label inputs')
    event = np.where(z.y.gt(z.B),np.where(z.jump.gt(z.y/2.),0,1),2)
    return np.where(z.drop_train,-1,event)


@lru_cache(None)
def prepare(end):
    x,z,_ = wait571.prepare(end)
    x = x.assign(state=states(x))
    z = z.assign(route=labels(z)).merge(x[KEY+['state']],on=KEY,validate='many_to_one',how='left')
    if z.state.isna().any():
        raise ValueError('missing origin')
    return x,z,None


def moments(g):
    b = g.state.to_numpy(int)
    c = g.route.to_numpy(int)
    if not (np.isin(b,range(4)).all() and np.isin(c,range(3)).all()):
        raise ValueError('class')
    idx = 3*b+c
    return (np.bincount(idx,minlength=12).reshape(4,3),
            np.bincount(idx,weights=g.ratio.to_numpy(),minlength=12).reshape(4,3))


def refine(c,y,parent):
    exposure = c.sum(axis=-1)
    high = c[...,:2].sum(axis=-1)
    q,d,mu,m = parent
    return (smooth(high,exposure,q),smooth(c[...,0],high,d),smooth(y,c,mu),
            smooth(y.sum(axis=-1),exposure,m))


def probabilities(q,d):
    return np.column_stack([q*d,q*(1.-d),1.-q])


def formulas(own,donors):
    c,y = own
    group = refine(*(t.sum(axis=0) for t in donors),(.5,.5,1.,1.))
    prior = refine(c.sum(axis=0),y.sum(axis=0),group)
    coarse = refine(c.reshape(2,2,3).sum(axis=1),y.reshape(2,2,3).sum(axis=1),prior)
    qa,da,ma,level = parent = tuple(np.repeat(v,2,axis=0) for v in coarse)
    qb,db,mb,direct = refine(c,y,parent)
    control = probabilities(qa,da)
    t = (control*ma).sum(axis=1)
    def record(p,mu):
        return np.column_stack([p,control,(p*mu).sum(axis=1),t,direct])
    out = {5:record(probabilities(qb,da),ma),22:record(probabilities(qa,db),ma),
           63:record(control,mb)}
    for tab in out.values():
        probabilities_matrix = tab[:,:6].reshape(-1,3)
        if not (np.isfinite(tab).all() and (tab[:,6:]>0.).all()
                and (probabilities_matrix>=0.).all() and (probabilities_matrix<=1.).all()
                and np.all(abs(probabilities_matrix.sum(axis=1)-1.)<=1.e-12)):
            raise ValueError('mixture')
    return out


def panel(groups,h):
    data = {t:history(g) for t,g in groups}
    stats = {t:moments(g) for t,(_,_,g) in data.items() if g is not None and len(g)>=22}
    result = {}
    for t,(n,level,g) in data.items():
        cnt = moments(g)[0] if g is not None else np.zeros((4,3),int)
        tab = None
        if t in stats:
            other = [v for i,v in stats.items() if i!=t]
            donors = tuple(sum((v[k] for v in other),np.zeros_like(x))
                           for k,x in enumerate(stats[t]))
            tab = formulas(stats[t],donors)
        result[t] = n,level,cnt,tab
    return result


fit = partial(runner.fit,panel=panel)


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def preflight():
    wait571.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_route568.py','tests/gl3v_gibrid/test_pause572.py'],check=True)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(570,check or all_cuts,572)
    preflight()
    if all_cuts:
        decision = ROOT/'early_572/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_572').mkdir(exist_ok=True)
        day.save(ROOT/'deep_572/COEF.csv',runner.coefficients(True,572,trained).to_csv(index=False),check)
    else:
        runner.early(check,572,prepare,trained)
