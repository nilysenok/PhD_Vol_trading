"""K541. Conditional impact by time of day on the immediately completed session."""
from functools import lru_cache
import sys
import numpy as np
import pandas as pd
from . import krug537_539 as stage
from .krug537_539 import settled, KEY, ROOT, day, EXTRA
from .clock532 import fit, adjust, FEATURES

SLOTS = 51


def seasonal(a):
    return pd.DataFrame(a).shift(1).rolling(22,min_periods=11).median().to_numpy()


def slots(bars,dates):
    time = bars.timestamp
    minute = time.dt.hour*60+time.dt.minute
    keep = minute.between(600,1100)&bars.volume.gt(0)
    part = bars[keep]
    d = pd.Index(dates).get_indexer(time[keep].dt.normalize())
    k = ((minute[keep]-600)//10).to_numpy()
    a = np.full((len(dates),SLOTS,4),np.nan)
    p = part.close.to_numpy()
    body = np.log(p/part.open.to_numpy())
    height = np.log(part.high.to_numpy()/part.low.to_numpy())
    data = np.column_stack([part.volume.to_numpy()*p,body,height,p])
    valid = (d>=0)&np.isfinite(data).all(1)
    a[d[valid],k[valid]] = data[valid]
    return a


def measure(grid):
    v,r,h,close = np.moveaxis(grid,-1,0)
    typical,scale = seasonal(v),seasonal(h)
    ok = np.isfinite(grid).all(2)&(v>0)&(typical>0)&(scale>0)
    pair = ok[:,:-1]&ok[:,1:]
    x = np.divide(v,typical,out=np.zeros_like(v),where=ok)
    y = np.divide(abs(r),scale,out=np.zeros_like(v),where=ok)
    z = np.divide((h-abs(r)).clip(min=0),scale,out=np.zeros_like(v),where=ok)
    x,y,z,r = [a[:,:-1] for a in (x,y,z,r)]
    b = np.log(np.divide(close[:,1:],close[:,:-1],out=np.ones_like(r),where=pair))
    norm = r*r+b*b
    continuation = np.divide(2*r*b,norm,out=np.zeros_like(b),where=norm>0)
    both = np.where(pair,x+y,1.)
    w = (x-1)/(x+1)
    raw = np.stack((w,(y-x)/both,z/(1+z)*np.maximum(0,-w),y/both*continuation),axis=2)
    n = pair.sum(1)
    out = np.where(pair[:,:,None],raw,0.).sum(1)/n.clip(min=1)[:,None]
    out[n<24] = np.nan
    return out


def previous(dates,values,requests):
    pos = pd.Index(dates).searchsorted(requests,side='left')
    return np.vstack([np.full((1,values.shape[1]),np.nan),values])[pos]


@lru_cache(None)
def completed(end):
    x,z,_ = settled.profiles(end)
    ref = pd.read_csv(ROOT/'g006/personal/INPUT_AUDIT.csv')
    ref = ref[ref.source_id=='S02'].set_index(['block','ticker'])
    manifest = pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker'])
    values = np.full((len(x),4),np.nan)
    for t,b in x.groupby('ticker'):
        bars = settled.flow.read(t,end,ref)
        if day.audit.digest(bars)!=manifest.loc[(end,t),'sha256']:
            raise ValueError('input changed')
        values[b.index] = measure(slots(bars,b.date))
    return x,z,values


def attach(x,z,data):
    x = x.copy()
    # Regression interface: activity followed by the three incremental signals.
    cols = FEATURES[3:]
    x[cols] = np.nan
    for _,b in x.groupby('ticker'):
        x.loc[b.index,cols] = previous(b.date,data[b.index],b.date)
    return x,z.merge(x[KEY+cols],on=KEY,validate='many_to_one'),None


@lru_cache(None)
def prepare(end):
    return attach(*completed(end))


def summary(year,data):
    y = data[data.date.dt.year==year]
    return dict(year=year,dates=y.date.nunique(),rows=len(y),available=y.width.notna().sum(),
                **{f'p{k}':y[s].abs().gt(1.e-12).sum()
                   for k,s in zip([5,22,63],FEATURES[4:])})


def support(year):
    return summary(year,prepare(f'{year}-12-31')[0])


if __name__=='__main__':
    stage.early(538,sys.modules[__name__],support,'--check' in sys.argv)
