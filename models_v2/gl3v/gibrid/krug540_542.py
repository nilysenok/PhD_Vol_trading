"""K543. Personal transition support, persistence and peer exit rates."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd

from . import phase539 as old, krug537_539 as stage
from .krug531_533 import warmup, execute, KEY, K, ROOT, day

FEATURES = old.FEATURES
EXTRA = ('support.csv','registry.csv')
PARENT = np.array([0,1,2,3,4,5,2])
ALLOWED = np.ones((6,6),bool)
ALLOWED[np.ix_([1,2],[1,4])] = False
ALLOWED[np.ix_([0,3,4],[2,3])] = False


def preflight():
    stage.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_support540.py','tests/gl3v_gibrid/test_edge541.py',
                    'tests/gl3v_gibrid/test_obs542.py'],check=True)


def age(z):
    out = z.copy()
    out[1:] = np.where((z[1:]==2)&(z[:-1]==2),6,z[1:])
    return out


def history(x):
    b = x[KEY].copy()
    extended = x.groupby('ticker').code.transform(lambda s: age(s.to_numpy()))
    b['prior_code'] = extended.groupby(x.ticker).shift(fill_value=5)
    return b


@lru_cache(None)
def prepare(end):
    x,z,_ = old.prepare(end)
    hist = history(x)
    def replace(b):
        return b.drop(columns='prior_code').merge(hist,on=KEY,validate='many_to_one')
    return replace(x),replace(z),None


def counts(z,n):
    if not ((z>=0)&(z<n)).all():
        raise ValueError('state')
    return np.bincount(n*z[:-1]+z[1:],minlength=n*n).reshape(n,n)


def smooth(n,u):
    if (n<0).any() or np.any((n>0)&(u==0)):
        raise ValueError('impossible transition')
    out = (n+22*u)/(n.sum(1,keepdims=True)+22)
    np.testing.assert_allclose(out.sum(1),1.,rtol=0.,atol=2.e-15)
    return out


def laws(z,n,others):
    prior = ALLOWED*(1.+n.sum(0))
    prior /= prior.sum(1,keepdims=True)
    s = smooth(n,prior)
    u = np.pad(prior[PARENT],((0,0),(0,1)))
    u[[2,6],6] = u[[2,6],2]
    u[[2,6],2] = 0.
    memory = smooth(counts(age(z),7),u)
    pool = smooth(n,smooth(others,prior))
    return s,memory,pool


def propagate(law,h):
    s,m,p = (np.linalg.matrix_power(a,h+1) for a in law)
    # Columns 1..3 represent separate binary forecasts, not a joint law.
    out = s[PARENT].copy()
    out[:,2] = m[:,2]+m[:,6]
    out[:,3] = p[PARENT,3]
    return out,s[PARENT]


def estimates(x,cut):
    seq = {t:g.code[g.date<cut].to_numpy(dtype=int) for t,g in x.groupby('ticker')}
    matrices = {t:counts(z,6) for t,z in seq.items()}
    total = sum(matrices.values())
    return {t:laws(z,matrices[t],total-matrices[t]) for t,z in seq.items()}


def fit(data,cut):
    law = estimates(data[0],cut)
    model = old.fit(data,cut)
    return {(h,t):(pars,propagate(law[t],h)[0],a,table,n)
            for (h,t),(pars,_,a,table,n) in model.items()}


adjust = old.adjust


def support(branch):
    year = day.VAL[branch]
    data = prepare(f'{year}-12-31')
    cut = pd.Timestamp(year,1,1)
    model = fit(data,cut)
    x,z,_ = data
    laws_by_name = estimates(x,cut)
    for h,g in z[(z.date>=cut)&(z.tp.dt.year==year)&(z.y>0)].groupby('h'):
        result = adjust(g[KEY+FEATURES],h,model)[0]
        for target,k in enumerate(K,1):
            hit = g.code.eq(target)
            v = pd.DataFrame(index=g.index,columns=['q','p','s','forecast'],dtype=float)
            base = result[f'd{k}']
            for t,b in g.groupby('ticker'):
                _,probs,_,table,_ = model[h,t]
                prior,low,high,_ = table[target-1]
                source = b.prior_code.to_numpy(dtype=int)
                s = propagate(laws_by_name[t],h)[1][source,target]
                v.loc[b.index,'q'] = prior
                v.loc[b.index,'p'] = probs[source,target]
                v.loc[b.index,'s'] = s
                v.loc[b.index,'forecast'] = base.loc[b.index]*old.multiplier(s,prior,low,high)
            assert np.isfinite(v).all(axis=None)
            alarm = v.p.ge(.2)
            false = alarm&~hit
            ratio = result[k]/base
            diff = (g.y/base)*(1/ratio-1)+np.log(ratio)
            r = g.y/v.forecast
            def brier(p):
                return ((hit.astype(float)-p)**2).mean()
            yield dict(branch=branch,h=h,k=k,n=len(g),events=hit.sum(),dates=g.tp[hit].nunique(),
                q=v.q.mean(),p=v.p.mean(),s=v.s.mean(),brier0=brier(v.q),brier=brier(v.p),
                brier_s=brier(v.s),loss_s=(r-np.log(r)-1).groupby(g.ticker).mean().mean(),
                alerts=alarm.sum(),false=false.sum(),cost=diff[false].sum()/len(g))


def gate(path):
    before = ROOT/'early_539'
    keys = ['branch','h','k']
    d = pd.read_csv(path/'validation.csv')
    b = pd.read_csv(before/'validation.csv')
    pd.testing.assert_frame_equal(d[keys+['block','control','diagonal','n']],
                                  b[keys+['block','control','diagonal','n']],check_exact=True)
    d['win'] = d.model < np.minimum(d[['control','diagonal']].min(axis=1),b.model)
    outer = d.block.str.len().eq(4)
    q = d[outer].merge(pd.read_csv(path/'support.csv'),on=keys,validate='1:1')
    s = pd.read_csv(before/'transitions.csv')
    q = q.merge(s[keys+['brier','brier_dir','events','dates','n']],on=keys+['events','dates'],
                validate='1:1',suffixes=('','_old'))
    assert len(q)==18 and (q.n_y==q.n).all()
    q = q.merge(d[~outer].groupby(keys).win.mean().rename('share'),on=keys,validate='1:1')
    q['pass_all'] = (q.win & (q.share>.5) &
        (q.brier<q[['brier_old','brier_dir','brier0']].min(axis=1)) &
        (q.k.eq(5)|((q.brier<q.brier_s)&(q.model<q.loss_s))))
    print(q[['branch','h','k','win','share','pass_all']].to_string(index=False))


if __name__=='__main__':
    check = '--check' in sys.argv
    preflight()
    day.early(540,sys.modules[__name__],check)
    rows = pd.DataFrame([r for b in ('full','T2019') for r in support(b)])
    path = ROOT/'early_540'
    day.save(path/'support.csv',rows.to_csv(index=False),check)
    registry = rows[['branch','h','k','loss_s']].assign(
        period=rows.branch.map({'full':'val2016','T2019':'val2018'}),
        attempt=rows.k.ne(5).astype(int),full=0,test2019=0)
    day.save(path/'registry.csv',registry.to_csv(index=False),check)
    gate(path)
