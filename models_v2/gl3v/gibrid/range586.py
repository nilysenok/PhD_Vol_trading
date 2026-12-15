"""К589. Within-bar position and volume share changes in completed sessions."""
from .krug585_587 import source
from hashlib import sha256
from functools import partial,lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from . import origin583 as prior, krug564_566 as runner
from .krug579_581 import K, KEY, ROOT, mass, day, audit, sign, warmup, execute
from .round_batch import guard

SPEC = sys.modules[__name__]
EXTRA = (*runner.EXTRA,'BITS.csv')
fit = partial(runner.fit,spec=SPEC)
adjust = partial(runner.adjust,spec=SPEC)
all_forecasts = True
X = {k:f'edge{k}' for k in K}
T = {k:f'parent{k}' for k in K}
OK = dict.fromkeys(K,'local_ready')
FIELDS = [item for k in K for item in (T[k],X[k])]+['local_ready']
FEATURES = [*mass.FEATURES,*FIELDS]


def preflight():
    prior.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_range586.py'],check=True)


def panels(bars,dates):
    if (bars.timestamp.duplicated().any() or not bars.timestamp.is_monotonic_increasing
            or not dates.is_unique or not dates.is_monotonic_increasing):
        raise ValueError('calendar')
    t = bars.timestamp
    m = (t-t.dt.normalize())/pd.Timedelta(minutes=1)
    take = m.between(600,1100)
    minutes = m[take].to_numpy()
    idx = pd.DatetimeIndex(dates).get_indexer(t[take].dt.normalize())
    if (minutes%10).any() or (idx<0).any():
        raise ValueError('unexpected bar')
    cols = ((minutes-600)/10).astype(int)
    values = bars.loc[take,['open','high','low','close','volume']].to_numpy(float)
    arr = np.ones((5,len(dates),51))
    arr[:,idx,cols] = values.T
    valid = np.zeros(arr.shape[1:],bool)
    valid[idx,cols] = True
    o,h,l,c,v = arr
    valid &= (np.isfinite(arr).all(0)&(l>0)&(h>=np.maximum(o,c))&(l<=np.minimum(o,c))&(v>=0))
    arr[:,~valid] = 1.
    return arr,valid,int(len(values)-valid.sum())


def rotation(m,mask):
    j = np.arange(mask.shape[1])
    last = np.maximum.accumulate(np.where(mask,j,-1),axis=1)
    prev = np.roll(last,1,axis=1)
    prev = np.where(prev<0,last[:,[-1]],prev)
    return np.where(mask,np.take_along_axis(m,prev,axis=1),0)


def events(arr,valid):
    mask = valid[1:,:-1]&valid[1:,1:]&valid[:-1,:-1]
    n = mask.sum(1)
    o,h,l,c,v = arr[:,1:,:-1]
    def parts(value):
        volume = np.where(mask,value,0.)
        den = volume.sum(1,keepdims=True)
        return np.rint(np.divide(1.e6*volume,den,out=np.zeros_like(volume),
                                 where=den>0)).astype(np.int64),den[:,0]>0
    now,a = parts(v)
    old,b = parts(arr[4,:-1,:-1])
    m = now-old
    width = np.log(h/l)
    def ratio(value):
        z = np.divide(value,width,out=np.zeros_like(width),where=mask&(width>0))
        return np.rint(z*1.e6).astype(np.int64)
    def cov(x,y):
        return n*(x*y).sum(1)-x.sum(1)*y.sum(1)
    z = ratio(np.log(c/l)-np.log(h/c))
    body = ratio(np.log(c/o))
    after = z*np.sign(arr[3,1:,1:]-c).astype(np.int64)
    return np.column_stack((body.sum(1)<0,z.sum(1)<0,cov(abs(z),rotation(m,mask))>0,
                            cov(abs(z),m)>0,after.sum(1)>0,cov(after,m)>0,(n>=2)&a&b))


def history(raw,bars):
    flags = events(*panels(bars,raw.date)[:2])
    full = np.zeros((len(raw)+1,7))
    full[:,:6] = np.nan
    if len(raw)<22:
        return full
    rv = raw.rv.to_numpy(float)
    valid = (rv>0)&np.isfinite(rv)&~(raw.ticker.eq('IRAO')&raw.date.eq(mass.BREAK)).to_numpy()
    ready = np.lib.stride_tricks.sliding_window_view(valid,22).all(1)&flags[20:,6]
    full[22:,6] = ready
    full[22:,:6] = np.where(ready[:,None],flags[20:,:6],np.nan)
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


def coded(g,k):
    return g.rename(columns={T[k]:'joint_signed',X[k]:prior.base.X[k]})


def profile(g,k,w,z,level):
    return prior.base.profile(coded(g,k),k,w,z,level)


def forecast(g,s,k,label):
    return prior.base.forecast(coded(g,k),s,k,label)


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
            rows.append(dict(end=end,ticker=t,n=len(g),sha256=sha256(bits.tobytes(order='C')).hexdigest(),
                             invalid=panels(source(end)[t],g.date)[2]))
    day.save(path/'BITS.csv',pd.DataFrame(rows).to_csv(index=False),check)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(585,check or all_cuts,586)
    preflight()
    if all_cuts:
        decision = ROOT/'early_586/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_586').mkdir(exist_ok=True)
        dst = ROOT/'deep_586/COEF.csv'
        day.save(dst,runner.coefficients(True,586,trained).to_csv(index=False),check)
        export_bits(audit.ENDS[2:],dst.parent,check)
    else:
        prefixes()
        runner.early(check,586,trained,prepare,SPEC)
        export_bits(audit.ENDS[:2],ROOT/'early_586',check)
