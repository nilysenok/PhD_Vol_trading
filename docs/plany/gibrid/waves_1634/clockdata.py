"""Reconcile two independent extractions of the path of peers. No outcome inputs."""
from functools import lru_cache
import os,json
from pathlib import Path
import numpy as np
import pandas as pd
from ..waves_1134 import sync
from ..waves_884.bars import NAMES,ENDS,START,SOURCES,parts522
from .bank import HERE,ref
from .clock_signal import compute
from . import verify_clock


def extract(tag,end):
    sources=pd.read_csv(SOURCES).set_index(['end','ticker'],verify_integrity=True)
    data={}
    for name in NAMES:
        row=sources.loc[(end,name)]
        bars=parts522.read(name,end)
        assert len(bars)==row.rows and parts522.digest(bars)==row.sha256
        tm=bars.timestamp
        assert tm.is_monotonic_increasing and tm.is_unique and not tm.isna().any()
        days=tm.to_numpy(dtype='datetime64[D]').astype(int)
        minutes=((tm-tm.dt.normalize())/pd.Timedelta(minutes=1)).to_numpy()
        close=bars.close.to_numpy(dtype=float)
        assert np.isfinite(close).all() and (close>0).all() and days[-1]<=int(np.datetime64(end).astype(int))
        data[name]=(minutes.astype(int),close,days)
    axis=np.unique(np.concatenate([v[2] for v in data.values()]))
    axis=axis[axis>=int(np.datetime64(START,'D').astype(int))]
    a=sync.make(data,axis)[0]
    b=sync.make(data,axis,True)[0]
    sync.check(a,b)
    one=compute(a)
    two=verify_clock.compute(b)
    gap=sync.check(one,two)
    for R,func,expected in [(a,compute,one),(b,verify_clock.compute,two)]:
        k=len(axis)//2
        poisoned=R.copy()
        poisoned[k:]*=-.23
        sync.check(func(R[:k]),expected[:,:k])
        sync.check(func(poisoned)[:,:k],expected[:,:k])
        own=R.copy()
        own[:,:,4]=.15
        sync.check(func(own)[:,:,4],expected[:,:,4])
    print('CLOCK',tag,len(axis),gap,float(np.mean((one[0]>1e-10)!=(one[1]>1e-10))))
    return axis,one,two


def filename(branch):
    return Path(os.environ['GIBRID_CACHE']).parent/('clocks-'+branch+'.npz')


def make():
    seal={}
    early=None
    for tag in ('full','T2019'):
        axis,one,two=extract(tag,ENDS[tag])
        if early is not None:
            np.testing.assert_array_equal(early[0],axis[:len(early[0])])
            for a,b in zip(early[1:],(one,two)):
                sync.check(a,b[:,:len(early[0])])
        else:
            early=axis,one,two
        p=filename(tag)
        with p.open('xb') as f:
            np.savez(f,dates=axis,a=one,b=two)
        seal[tag]=ref.digest(p)
    seal['source']=ref.digest(SOURCES)
    print(json.dumps(seal))
    manifest=HERE/'CLOCK.json'
    if not manifest.exists():
        ref.store(manifest,seal)
    assert seal==json.loads(manifest.read_text())


@lru_cache(maxsize=2)
def load(tag):
    p=filename(tag)
    assert ref.digest(p)==json.loads((HERE/'CLOCK.json').read_text())[tag]
    with np.load(p,allow_pickle=False) as data:
        return data['dates'],data['a'],data['b']


def lag(s,alternate):
    tag='full' if s[0]<=np.datetime64('2016-12-31') else 'T2019'
    dates,a,b=load(tag)
    t=s.astype(int)
    ix=dates.searchsorted(t)-1
    assert ix.min()>=0 and np.all(dates[ix]<t)
    return (b if alternate else a)[:,ix,:]


if __name__=='__main__':
    assert __debug__
    make()
