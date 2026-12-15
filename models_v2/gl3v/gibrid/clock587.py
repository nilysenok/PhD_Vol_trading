"""К590. Prior-session prices on a participation clock and a reversed control."""
from .krug585_587 import panels,source
from .range586 import profile,forecast,OK,FIELDS,FEATURES,X,T
from hashlib import sha256
from functools import partial,lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from . import krug564_566 as runner
from .krug579_581 import K, KEY, ROOT, mass, day, audit, sign, warmup, execute
from .round_batch import guard

SPEC = sys.modules[__name__]
EXTRA = (*runner.EXTRA,'BITS.csv')
fit = partial(runner.fit,spec=SPEC)
adjust = partial(runner.adjust,spec=SPEC)
all_forecasts = True


def preflight():
    from . import krug585_587
    krug585_587.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_clock587.py'],check=True)


def boundaries(volume):
    cumulative = volume.cumsum(axis=1)
    cuts = [(5*cumulative<k*cumulative[:,[-1]]).sum(1)+1 for k in range(1,5)]
    grid = np.column_stack((np.zeros(len(volume),int),*cuts,np.full(len(volume),45)))
    return grid,(np.diff(grid,axis=1)==0).any(1)


def stats(price):
    d = np.rint(1.e8*np.log(price[:,1:]/price[:,:-1]))
    if not (np.abs(d)<=3.e8).all():
        raise ValueError('unsafe integer')
    d = d.astype(np.int64)
    return (d*d).sum(1),(d*abs(d)).sum(1),(d[:,1:]*d[:,:-1]).sum(1)


def events(price,volume):
    complete = (np.isfinite(price)&(price>0)).all(1)&(np.isfinite(volume)&(volume>=0)).all(1)
    base = complete&(volume==np.rint(volume)).all(1)&(volume<2**50).all(1)
    v = np.where(base[:,None],volume,0.).astype(np.int64)
    base &= (v.sum(1)>0)&(v.sum(1)<2**50)
    grid,dup = boundaries(v)
    rev,rd = boundaries(v[:,::-1])
    ready = base&~dup&~rd
    ix = np.flatnonzero(ready)
    p = price[ix]
    ej = stats(p)[0]
    ec,dc,ac = stats(p[:,::9])
    ev,dv,av = stats(np.take_along_axis(p,grid[ix],axis=1))
    er,dr,ar = stats(np.take_along_axis(p,rev[ix],axis=1))
    flags = np.zeros((len(price),10),bool)
    flags[ix,:6] = np.column_stack((ec>ej,ev>er,dc<0,dv<dr,ac>0,av>ar))
    flags[:,6:] = np.column_stack((ready,base,dup&base,rd&base))
    return flags


def history(raw,bars,counts=False):
    c,v = panels(bars,raw.date)
    flags = events(c[:,1:47],v[:,2:47])
    full = np.zeros((len(raw)+1,7))
    full[:,:6] = np.nan
    if len(raw)<22:
        return np.zeros(3,int) if counts else full
    rv = raw.rv.to_numpy(float)
    valid = (rv>0)&np.isfinite(rv)&~(raw.ticker.eq('IRAO')&raw.date.eq(mass.BREAK)).to_numpy()
    support = np.lib.stride_tricks.sliding_window_view(valid,22).all(1)
    if counts:
        return flags[21:-1,7:][support[:-1]].sum(0)
    ready = support&flags[21:,6]
    full[22:,6] = ready
    full[22:,:6] = np.where(ready[:,None],flags[21:,:6],np.nan)
    return full


@lru_cache(None)
def prepare(end):
    x,z,_ = mass.prepare(end)
    bars = source(end)
    f = np.empty((len(x),7))
    for t,g in x.groupby('ticker'):
        f[g.index] = history(g,bars[t])[:-1]
    if (f[:,6].astype(bool)&x.B.isna()).any():
        raise ValueError('support')
    x = x.join(pd.DataFrame(f,columns=FIELDS),validate='one_to_one')
    z = z.merge(x[KEY+FIELDS],on=KEY,how='left',validate='many_to_one')
    return x,z,None


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def prefixes():
    for year in (2016,2018):
        end = f'{year}-12-31'
        x,z,_ = prepare(end)
        pairs = z[z.date.dt.year.eq(year)&z.tp.dt.year.eq(year)&z.y.gt(0)]
        for t,g in x.groupby('ticker'):
            bars = source(end)[t]
            limits = pairs[pairs.ticker.eq(t)].groupby('h').date.agg(['min','max'])
            for s in pd.DatetimeIndex(limits.values.ravel()).unique():
                early = history(g.loc[g.date.lt(s),KEY+['rv']],bars[bars.timestamp.lt(s)])
                np.testing.assert_array_equal(g.loc[g.date.le(s),FIELDS].to_numpy(),early)


def export_bits(ends,path,check):
    rows = []
    for end in ends:
        x = prepare(end)[0]
        for t,g in x.groupby('ticker'):
            v = g[FIELDS].to_numpy()
            bits = np.where(v[:,6:]>0,v[:,:6],-1).astype(np.int8)
            base,dup,rev = history(g,source(end)[t],counts=True)
            rows.append(dict(end=end,ticker=t,n=len(g),sha256=sha256(bits.tobytes(order='C')).hexdigest(),
                             base=base,dup=dup,rev=rev))
    day.save(path/'BITS.csv',pd.DataFrame(rows).to_csv(index=False),check)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(585,check or all_cuts,587)
    preflight()
    if all_cuts:
        decision = ROOT/'early_587/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_587').mkdir(exist_ok=True)
        dst = ROOT/'deep_587/COEF.csv'
        day.save(dst,runner.coefficients(True,587,trained).to_csv(index=False),check)
        export_bits(audit.ENDS[2:],dst.parent,check)
    else:
        prefixes()
        runner.early(check,587,trained,prepare,SPEC)
        export_bits(audit.ENDS[:2],ROOT/'early_587',check)
