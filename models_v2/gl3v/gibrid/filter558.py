"""K561. Filter only completed sessions. The Gaussian law defines a working feature."""
from math import fsum, sqrt
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.special import erf

from . import bv558 as audit, krug549_551 as mem
from .krug513_515 import BREAK, KEY, K, HS

START = pd.Timestamp('2014-10-01')
FIELDS = [s for k in K for s in (f'm{k}', f'v{k}', f'last{k}', f'missing{k}')]
FEATURES = ['B', *mem.mix.edge.COMMON[:3], *FIELDS]


def average(a):
    return fsum(a)/len(a) if len(a) else np.nan


def measure(frame):
    if (frame.duplicated(KEY).any() or frame.ticker.nunique()!=17
            or not frame.index.equals(pd.RangeIndex(len(frame)))):
        raise ValueError('calendar')
    w = np.full(len(frame),np.nan)
    records,scales = [],{}
    groups = frame.groupby('ticker',sort=True).indices
    dates = frame.date.to_numpy()
    early = dates<START.to_datetime64()
    raw = (frame.rv-frame.jump).to_numpy()
    if not (np.isfinite(raw)&(raw>=0)).all():
        raise ValueError('continuous proxy')
    for t,ix in groups.items():
        if (np.diff(dates[ix])<=np.timedelta64(0,'D')).any():
            raise ValueError('order')
        c = raw[ix]
        before = c[early[ix]&(c>0)]
        scales[t] = np.median(before) if len(before)>=22 else np.nan
        w[ix] = np.log1p(c/scales[t])
    w[(frame.ticker.eq('IRAO')&frame.date.eq(BREAK)).to_numpy()] = np.nan
    wide = frame[KEY].assign(w=w).pivot(index='date',columns='ticker',values='w')
    out = {}
    for t,ix in groups.items():
        other = wide.drop(columns=t).reindex(dates[ix]).to_numpy()
        peers = np.array([average(row) for row in other])
        own = w[ix]
        for k,r in zip(K,(own,peers,own-peers)):
            a = r[early[ix]&np.isfinite(r)]
            mu = average(a)
            sd = sqrt(average((a-mu)**2))
            ok = len(a)>=22 and sd>0. and np.ptp(a)>0
            out[t,k] = (r-mu)/sd if ok else np.full(len(ix),np.nan)
            records.append(dict(ticker=t,k=k,s0=scales[t],n=len(a),mu=mu,sd=sd,ok=ok))
    return groups,out,records


def calibrate(chains):
    """Lag products use positions on each personal axis, without squeezing gaps."""
    info = {}
    for lag in (1,2):
        terms,days = [],set()
        for dates,w in chains:
            a = w[lag:]*w[:-lag]
            ok = np.isfinite(a)
            terms.extend(a[ok])
            days.update(dates[lag:][ok])
        info.update({f'r{lag}':average(terms), f'n{lag}':len(terms), f'days{lag}':len(days)})
    n = info['n1']
    top = n/(n+1)
    a = min(max(info['r1'],0.),top) if n else 0.
    weak = not n or not info['n2'] or a<=1/sqrt(n)
    phi,lam = 0.,0.
    limited = False
    if not weak:
        ratio = info['r2']/a
        phi = min(top,max(a,ratio))
        lam = sqrt(a/phi)
        limited = phi!=ratio
    return dict(**info,phi=phi,lam=lam,weak=weak,observed=lam==1.,
                limited_r1=bool(n and a!=info['r1']),limited_ratio=limited)


def filter_before(w,phi,lam):
    if not (0.<=phi<1. and 0.<=lam<=1.):
        raise ValueError('inadmissible parameters')
    m,v,last,missing = 0.,1.,0.,True
    out = np.empty((len(w),4))
    for j,x in enumerate(w):
        out[j] = m,v,last,missing
        missing = not np.isfinite(x)
        last = 0. if missing else x
        if not missing:
            if lam==1.:
                m,v = x,0.
            else:
                gain = v*lam/(lam*lam*v+1.-lam*lam)
                m += gain*(x-lam*m)
                v = min(1.,max(0.,v*(1.-gain*lam)))
        m,v = phi*m,1.-phi**2*(1.-v)
    return out


def moments(g,h,k,pars):
    if h not in HS:
        raise ValueError('horizon')
    phi,lam = pars[k]['phi'],pars[k]['lam']
    m,v,last,missing = g[[f'm{k}',f'v{k}',f'last{k}',f'missing{k}']].to_numpy().T
    f = phi**h
    a = f*m
    b = 1.-f*f*(1.-v)
    shift = phi**(h+1)*lam
    one = shift*last
    var = np.where(missing.astype(bool),1.,1.-shift**2)
    return a,b,one,var


def score(m,v):
    return .5*erf(m/np.sqrt(2.*(1.+v)))


def attach(frame):
    groups,measured,stats = measure(frame)
    dates = frame.date.to_numpy()
    initial = dates<START.to_datetime64()
    params = {}
    data = np.full((len(frame),len(FIELDS)),np.nan)
    for j,k in enumerate(K):
        chains = [(dates[ix][initial[ix]],measured[t,k][initial[ix]]) for t,ix in groups.items()]
        p = params[k] = calibrate(chains)
        for t,ix in groups.items():
            use = ~initial[ix]
            data[ix[use],4*j:4*j+4] = filter_before(measured[t,k][use],p['phi'],p['lam'])
    return frame[KEY].join(pd.DataFrame(data,columns=FIELDS)),params,pd.DataFrame(stats)


@lru_cache(None)
def prepare(end):
    frame = audit.matrix(end)
    ref = pd.read_csv(audit.OUT/'sources.csv').set_index(['end','ticker'])
    for t,g in frame.groupby('ticker'):
        if audit.digest(g)!=ref.loc[(end,t),'source_sha']:
            raise ValueError('A558 source')
    measured,pars,info = attach(frame)
    x,z,_ = mem.prepare(end)
    pd.testing.assert_frame_equal(x[KEY+['rv']],frame[KEY+['rv']],check_exact=True)
    by_target = frame[KEY+['rv','jump']].rename(columns={'date':'tp','rv':'observed'})
    z = z.merge(by_target,on=['ticker','tp'],how='left',validate='many_to_one')
    if not z.observed.eq(z.y).all():
        raise ValueError('target')
    def enrich(table):
        return table.merge(measured,on=KEY,how='left',validate='many_to_one')
    return enrich(x),enrich(z),(pars,info)
