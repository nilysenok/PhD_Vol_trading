"""Reconcile two independent extractions of the path of peers. No outcome inputs."""
from functools import lru_cache
import os,json
from pathlib import Path
import numpy as np
import pandas as pd
from ..waves_1134 import sync
from ..waves_884.bars import NAMES,ENDS,START,SOURCES,parts522
from .bank import HERE,ref
from .h22.project import compute
from . import verify_project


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
    two=verify_project.compute(b)
    gap=sync.check(one,two)
    for R,func,expected in [(a,compute,one),(b,verify_project.compute,two)]:
        k=len(axis)//2
        poisoned=R.copy()
        poisoned[k:]*=-.23
        sync.check(func(R[:k]),expected[:,:,:k])
        sync.check(func(poisoned)[:,:,:k],expected[:,:,:k])
    def count(year,values):
        ids=np.where(axis.astype('datetime64[D]').astype('datetime64[Y]').astype(int)+1970==year)[0]-1
        check=values[:,:,ids]
        covered=np.isfinite(check).sum(2).min(axis=2)
        different=(abs(check[:,0]-check[:,1])>1e-10).sum(1).min(-1)
        return covered,different
    def select(r,fun):
        v=np.flatnonzero(np.isfinite(r).all(2).sum(1)>=10)
        values=fun(r[v])
        out=np.full((3,2,len(r),17),np.nan)
        for k,h in enumerate((1,5,22)):
            # An issue always uses yesterday's last available measurements or no signal.
            left=22+h-1
            right=np.arange(left,len(v))
            before=v[right-left]
            after=v[right]
            bad=np.datetime64('2015-01-20','D').astype(int)
            ok=((after-before)<2*(22+h))&((axis[before]>bad)|(axis[after]<bad))
            out[k][:,after[ok]]=values[k][:,right[ok]]
        return out
    new=select(a,compute)
    alt=select(b,verify_project.compute)
    gap=max(gap,sync.check(new,alt))
    for R,func,expected in [(a,compute,new),(b,verify_project.compute,alt)]:
        k=len(axis)//2
        poisoned=R.copy()
        poisoned[k:]=np.nan
        sync.check(select(R[:k],func),expected[:,:,:k])
        sync.check(select(poisoned,func)[:,:,:k],expected[:,:,:k])
    for yr in (2016,2018):
        if yr>int(end[:4]):
            continue
        print('STRICT',tag,yr,[v.tolist() for v in count(yr,one)],flush=True)
        covered,different=count(yr,new)
        print('PROJECT',tag,yr,gap,covered.tolist(),different.tolist(),flush=True)
        assert np.min(covered)>=22 and np.min(different)>0
    return axis,one,two,new,alt


def filename(branch):
    return Path(os.environ['GIBRID_CACHE']).parent/('project-'+branch+'.npz')


def make():
    seal={}
    early=None
    for tag in ('full','T2019'):
        axis,one,two,new,alt=extract(tag,ENDS[tag])
        if early is not None:
            np.testing.assert_array_equal(early[0],axis[:len(early[0])])
            for a,b in zip(early[1:],(one,two,new,alt)):
                sync.check(a,b[:,:,:len(early[0])])
        else:
            early=axis,one,two,new,alt
        p=filename(tag)
        with p.open('xb') as f:
            np.savez(f,dates=axis,a=new,b=alt,x=one,y=two)
        seal[tag]=ref.digest(p)
    seal['source']=ref.digest(SOURCES)
    print(json.dumps(seal))
    manifest=HERE/'PROJECT.json'
    if not manifest.exists():
        ref.store(manifest,seal)
    assert seal==json.loads(manifest.read_text())


@lru_cache(maxsize=2)
def load(tag):
    p=filename(tag)
    assert ref.digest(p)==json.loads((HERE/'PROJECT.json').read_text())[tag]
    with np.load(p,allow_pickle=False) as data:
        return data['dates'],data['a'],data['b']


def lag(s,alternate):
    tag='full' if s[0]<=np.datetime64('2016-12-31') else 'T2019'
    dates,a,b=load(tag)
    t=s.astype(int)
    ix=dates.searchsorted(t)-1
    assert ix.min()>=0 and np.all(dates[ix]<t)
    return (b if alternate else a)[:,:,ix,:]


if __name__=='__main__':
    assert __debug__
    make()
