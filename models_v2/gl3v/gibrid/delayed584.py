"""K587. Exact components of delayed fast-vs-slow QLIKE advantages."""
from functools import lru_cache,partial
import subprocess
import sys
import numpy as np
import pandas as pd
from . import origin583 as prior, krug564_566 as runner
from .krug579_581 import K, KEY, ROOT, mass, day, audit, sign
from .round_batch import guard

SPEC = sys.modules[__name__]
EXTRA = (*runner.EXTRA,'BITS.csv')
fit = partial(runner.fit,spec=SPEC)
all_forecasts = True
X = dict(zip(K,['level_win','regular_win','excess_win']))
OK = dict.fromkeys(K,'delay_ready')
FIELDS = ['total_up',*X.values(),'delay_ready']
HS = (1,5,22)
FEATURES = [*mass.FEATURES,*[f'{name}_{h}' for h in HS for name in FIELDS]]


def preflight():
    prior.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_delayed584.py'],check=True)


def contributions(a,b,y,j):
    if (y.ndim!=2 or y.shape[1]!=5 or any(v.shape!=y.shape for v in (a,b,j))
            or not np.isfinite([a,b,y,j]).all() or not ((a>0)&(b>0)&(y>0)&(j>=0)&(j<=y)).all()):
        raise ValueError('mature sample')
    d,l = 1./b-1./a,np.log(b/a)
    def mean(v):
        return v.mean(1)
    def cov(v):
        return mean((d-mean(d)[:,None])*(v-mean(v)[:,None]))
    result = np.column_stack((mean(l)+mean(d)*mean(y),cov(y-j),cov(j)))
    error = abs(result.sum(1)-mean(y*d+l))
    if not (error<=1.e-11*(1.+mean(abs(d*y)+abs(l)))).all():
        raise ArithmeticError('decomposition')
    return result


def experts(w,h):
    if h not in HS or w.ndim!=2 or w.shape[1]!=h+27:
        raise ValueError('memory')
    # w[:,0] is the last mature observation, at calendar position s-1.
    start = np.arange(5)+h+1
    return tuple(w[:,start[:,None]+np.arange(n)].mean(2) for n in (5,22))


def history(raw,h):
    if raw.date.duplicated().any() or not raw.date.is_monotonic_increasing or raw.ticker.nunique()!=1:
        raise ValueError('calendar')
    out = np.zeros((len(raw)+1,5))
    out[:,:4] = np.nan
    length = h+27
    if len(raw)<length:
        return out
    def lagged(x):
        return np.lib.stride_tricks.sliding_window_view(x,length)[:,::-1]
    rv = raw.rv.to_numpy(float)
    jumps = raw.jump.to_numpy(float)
    valid = (np.isfinite(rv)&(rv>0)&np.isfinite(jumps)&(jumps>=0)&(jumps<=rv)&
             ~(raw.ticker.eq('IRAO')&raw.date.eq(mass.BREAK)).to_numpy())
    rows = np.flatnonzero(lagged(valid).all(1))
    w = lagged(rv)[rows]
    a,b = experts(w,h)
    parts = contributions(a,b,w[:,:5],lagged(jumps)[rows,:5])
    scaled = np.rint(w[:,:22]*1.e12)
    if (scaled>=2**56).any():
        raise ValueError('unsafe integer')
    q = scaled.astype(np.int64)
    t = 17*q[:,:5].sum(1)>5*q[:,5:].sum(1)
    bits = (2.*t[:,None]-1.)*parts>1.e-12
    out[length+rows] = np.column_stack((t,bits,np.ones(len(rows))))
    return out


@lru_cache(None)
def prepare(end):
    x,z,_ = mass.prepare(end)
    raw = audit.matrix(end)
    refs = pd.read_csv(audit.OUT/'sources.csv').set_index(['end','ticker'])
    pd.testing.assert_frame_equal(x[KEY+['rv']],raw[KEY+['rv']],check_exact=True)
    by_h = []
    for h in HS:
        sig = np.empty((len(x),5))
        for t,g in raw.groupby('ticker'):
            if audit.digest(g)!=refs.loc[(end,t),'source_sha']:
                raise ValueError('A558 changed')
            sig[g.index] = history(g,h)[:-1]
        if (sig[:,4].astype(bool)&x.B.isna()).any():
            raise ValueError('support')
        f = pd.DataFrame(sig,columns=FIELDS)
        x = x.join(f.add_suffix(f'_{h}'),validate='one_to_one')
        by_h.append(f.join(x[KEY]).assign(h=h))
    z = z.merge(pd.concat(by_h),on=[*KEY,'h'],how='left',validate='one_to_one')
    return x,z,None


def coded(g,k):
    return g.rename(columns={'total_up':'joint_signed',X[k]:prior.base.X[k]})


def profile(g,k,w,z,level):
    return prior.base.profile(coded(g,k),k,w,z,level)


def forecast(g,s,k,label):
    return prior.base.forecast(coded(g,k),s,k,label)


def adjust(q,h,model,extra=False):
    current = q.rename(columns={f'{c}_{h}':c for c in FIELDS})
    return runner.adjust(current,h,model,extra,SPEC)


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def prefixes():
    for year in (2016,2018):
        end = f'{year}-12-31'
        x,z,_ = prepare(end)
        raw = audit.matrix(end)
        pairs = z[z.date.dt.year.eq(year)&z.tp.dt.year.eq(year)&z.y.gt(0)]
        for t,g in raw.groupby('ticker'):
            limits = pairs[pairs.ticker.eq(t)].groupby('h').date.agg(['min','max'])
            for h,b in limits.iterrows():
                for s in b:
                    early = history(g[g.date.lt(s)],h)
                    stored = x.loc[g.index[g.date.le(s)],[f'{c}_{h}' for c in FIELDS]]
                    np.testing.assert_array_equal(stored.to_numpy(),early)


def export_bits(ends,path,check):
    from hashlib import sha256
    rows = []
    for end in ends:
        x = prepare(end)[0]
        for ticker,g in x.groupby('ticker'):
            for h in HS:
                values = g[[f'{c}_{h}' for c in FIELDS]].to_numpy()
                bits = np.where(values[:,4:]>0,values[:,:4],-1).astype(np.int8)
                rows.append(dict(end=end,ticker=ticker,h=h,n=len(g),
                                 sha256=sha256(bits.tobytes(order='C')).hexdigest()))
    day.save(path/'BITS.csv',pd.DataFrame(rows).to_csv(index=False),check)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(582,check or all_cuts,584)
    preflight()
    if all_cuts:
        decision = ROOT/'early_584/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_584').mkdir(exist_ok=True)
        dst = ROOT/'deep_584/COEF.csv'
        day.save(dst,runner.coefficients(True,584,trained).to_csv(index=False),check)
        export_bits(audit.ENDS[2:],dst.parent,check)
    else:
        prefixes()
        runner.early(check,584,trained,prepare,SPEC)
        export_bits(audit.ENDS[:2],ROOT/'early_584',check)
