"""Last observable personal RV and the earlier within-block morning it measures."""
from functools import lru_cache
from pathlib import Path
import os,json
import numpy as np
from ..waves_884 import bars
from .bank import restore,HERE,ref


def settle(s,h,histories):
    index=np.full((len(s),17),-1,dtype=int)
    facts=np.zeros((len(s),17))
    for i,(calendar,rv) in enumerate(histories):
        last=calendar.searchsorted(s)-1
        assert last.min()>=0
        early=last-h
        pos=early.clip(min=0)
        origin=s.searchsorted(calendar[pos]).clip(max=len(s)-1)
        ready=(early>=0)&(calendar[pos]==s[origin])&(rv[last.clip(min=0)]>0)
        ready[1:]&=last[1:]!=last[:-1]
        assert np.all(calendar[last[ready]]<s[ready]) and np.all(s[origin[ready]]<s[ready])
        index[ready,i]=origin[ready]
        facts[ready,i]=rv[last[ready]]
    return index,facts


def file(tag):
    return Path(os.environ['GIBRID_CACHE']).parent/('ages-'+tag+'.npz')


@lru_cache(maxsize=4)
def history(tag,alternate):
    p=file(tag)
    assert ref.digest(p)==json.loads((HERE/'DUE.json').read_text())[tag]
    with np.load(p,allow_pickle=False) as pack:
        return [(pack['d'+n],pack[('b' if alternate else 'a')+n]) for n in bars.NAMES]


def due(s,h,alternate):
    return matched(s.astype("datetime64[D]").tobytes(),h,alternate)


@lru_cache(maxsize=384)
def matched(stamps,h,alternate):
    s=np.frombuffer(stamps,dtype="datetime64[D]")
    from . import verify_settle
    tag='full' if s[0]<=np.datetime64('2016-12-31') else 'T2019'
    func=verify_settle.settle if alternate else settle
    return func(s,h,history(tag,alternate))


def trial(s,h,a,b):
    from . import verify_settle
    i,r=settle(s,h,a)
    j,q=verify_settle.settle(s,h,b)
    np.testing.assert_array_equal(i,j)
    np.testing.assert_allclose(r,q,rtol=1e-10,atol=1e-14)
    assert (i<np.arange(len(s))[:,None]).all() and np.array_equal(i>=0,r>0)
    return i,r


def build():
    assert bars.material()==json.loads((bars.HERE/'SUPPORT.json').read_text())
    db=restore(Path(os.environ['GIBRID_CACHE']))
    manifest={}
    for tag in ('full','T2019'):
        store={}
        for name in bars.NAMES:
            d,x=bars.CACHE[tag][name]
            raw=bars.parts522.read(name,bars.ENDS[tag])
            v,y=bars.rawcheck.extract(raw,name)
            bars.check_pair(d,x,(v,y))
            store['d'+name]=d
            store['a'+name]=x[:,0]
            store['b'+name]=y[:,0]
        with file(tag).open('xb') as f:
            np.savez(f,**store)
        manifest[tag]=ref.digest(file(tag))
        a,b=[[(store['d'+n],store[version+n]) for n in bars.NAMES] for version in ('a','b')]
        counts=[]
        for key,x in db.items():
            if not key.startswith(tag+'_'):
                continue
            h=int(key.split('_')[-1])
            s=x['s']
            idx,r=trial(s,h,a,b)
            k=len(s)//2
            def truncate(data):
                return [(d[d<s[k]],v[d<s[k]]) for d,v in data]
            def poison(data):
                return [(d,np.where(d>=s[k],.0321,v)) for d,v in data]
            for ii,rr in [trial(s[:k+1],h,truncate(a),truncate(b)),trial(s,h,poison(a),poison(b))]:
                np.testing.assert_array_equal(ii[:k+1],idx[:k+1])
                np.testing.assert_array_equal(rr[:k+1],r[:k+1])
            t,i=np.where(idx>=0)
            j=idx[t,i]
            assert np.all(x['v'][j,i]<s[t])
            np.testing.assert_allclose(r[t,i],x['y'][j,i],rtol=1e-10,atol=1e-14)
            if 'Q' not in key:
                counts.append(int((idx>=0).sum(0).min()))
        assert min(counts)>=22
        print(tag,counts,flush=True)
    seal=HERE/'DUE.json'
    if not seal.exists():
        ref.store(seal,manifest)
    assert json.loads(seal.read_text())==manifest


if __name__=='__main__':
    assert __debug__
    build()
