"""K516 + K516A. Partial pooling across 51 tasks by realized date."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from .krug159_161 import ENDS,K,source,warmup,run
from .krug507_509 import predict
from .state66 import source as raw
from .round_report import ROOT,save

KEY = ['ticker','date']
HS = (1,5,22)
VAL = {'full':2016,'T2019':2018,'extended':2016}
BREAK = pd.Timestamp('2015-01-20')


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_pool513.py'],check=True)


def design(a):
    x = a.loc[a.date.ge('2014-01-01'),KEY+['rv']].sort_values(KEY).reset_index(drop=True)
    if x.duplicated(KEY).any() or x.ticker.nunique()!=17:
        raise ValueError('calendar')
    x['broken'] = x.ticker.eq('IRAO') & x.date.eq(BREAK)
    levels = x.rv.where((x.rv>0)&np.isfinite(x.rv)&~x.broken)
    # State identified after the close of each personal session.
    def window(n):
        return levels.groupby(x.ticker).transform(lambda z:z.rolling(n).mean())
    avg = window(22)
    short = window(5)
    prior = window(17).groupby(x.ticker).shift(5)
    flag = short.gt(prior).astype(float).where(avg.notna())
    x['B'] = avg.groupby(x.ticker).shift()
    x[5] = 0.
    x[22] = flag.groupby(x.ticker).shift()
    # lookup by latest observed date strictly before query, including missing states
    wide = flag.groupby(x.ticker).indices
    peer = np.zeros(len(x))
    for ticker,ix in wide.items():
        pos = np.searchsorted(x.date.to_numpy()[ix],x.date.to_numpy(),side='left')
        last = np.r_[np.nan,flag.to_numpy()[ix]][pos]
        peer += np.where(x.ticker.eq(ticker),0.,last)
    x[63] = np.where(np.isfinite(peer),(peer>=9).astype(float),np.nan)
    return x


def labels(x):
    parts = []
    for h in HS:
        t = x.groupby('ticker')[['date','rv','broken']].shift(-h)
        z = x[KEY+['B',5,22,63]].assign(h=h,tp=t.date,y=t.rv,drop_train=t.broken.eq(True))
        parts.append(z.loc[z.B.notna()&z.y.ge(0)&np.isfinite(z.y)])
    a = pd.concat(parts,ignore_index=True)
    if not a.tp.gt(a.date).all():
        raise ValueError('delay')
    return a.assign(r=a.y/a.B)


def posterior(a,k,cut):
    train = a.loc[(a.tp<cut)&~a.drop_train&a[k].notna()]
    daily = train.groupby([k,'tp']).r.mean()
    level = daily.groupby(level=0).agg(['sum','size'])
    glob = (level['sum']+22)/(level['size']+22)
    daily = train.groupby([k,'h','tp']).r.mean()
    group = daily.groupby(level=[0,1]).agg(['sum','size'])
    center = (group['sum']+22*group.index.get_level_values(0).map(glob).to_numpy())/(group['size']+22)
    leaf = train.groupby([k,'h','ticker']).r.agg(['sum','size'])
    own = (leaf['sum']+22*center.reindex(leaf.index.droplevel(2)).to_numpy())/(leaf['size']+22)
    return glob,center,own


def estimate(q,k,post):
    glob,group,own = post
    keys = pd.MultiIndex.from_frame(q[[k,'h','ticker']])
    def at(s,idx):
        return pd.Series(s.reindex(idx).to_numpy(),index=q.index)
    m = at(own,keys).fillna(at(group,keys.droplevel(2))).fillna(q[k].map(glob)).fillna(1.)
    return (q.B*m).where(q[k].notna())


def validation(branch):
    year = VAL[branch]
    a = labels(design(raw(f'{year}-12-31')))
    blocks = list(pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'))+[pd.Period(str(year),freq='Y')]
    for b in blocks:
        q = a.loc[(a.date>=b.start_time)&(a.tp<=b.end_time)]
        for k in K:
            v = estimate(q,k,posterior(a,k,b.start_time))
            for h in HS:
                subset = q.loc[q.h.eq(h)&v.notna()]
                z = subset.loc[subset.y>0]
                def loss(f):
                    r = z.y/f.loc[z.index]
                    return (r-np.log(r)-1).groupby(z.ticker).mean().mean()
                base,model = loss(z.B),loss(v)
                yield dict(branch=branch,block=str(b),h=h,k=k,n=len(z),zeros=len(subset)-len(z),
                           base=base,model=model,delta=model-base,names=z.ticker.nunique())


def early(check):
    preflight()
    rows = [r for branch in ('full','T2019') for r in validation(branch)]
    path = ROOT/'early_513/validation.csv'
    path.parent.mkdir(exist_ok=True)
    save(path,pd.DataFrame(rows).to_csv(index=False),check)


if __name__=='__main__':
    early('--check' in sys.argv)
