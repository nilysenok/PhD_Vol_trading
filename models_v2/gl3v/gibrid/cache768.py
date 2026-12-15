"""Persist K771 daily matrices only after reproducing the complete audit."""
from pathlib import Path
from hashlib import sha256
import gzip
import pandas as pd
import numpy as np
from . import queue762,screen762,queue759
from . import screen768 as s,queue768 as r,cache621

VERSION=sha256(b''.join(Path(m.__file__).read_bytes() for m in (queue762,screen762,queue759,r.markets))+
               Path(s.__file__).read_bytes()+Path(r.__file__).read_bytes()+
               (s.ROOT/'kartochki/K771_krug768.md').read_bytes()+
               (r.a.OUT/'sources.csv').read_bytes()+(r.markets.OUT/'sources.csv').read_bytes()).hexdigest()


def path(tag):
    return s.ROOT/'g006'/'cache'/f'K771_{cache621.ENDS[tag]}_{VERSION}.gz'


def check(tag,x):
    info=pd.read_csv(s.DIR/'files.csv').set_index('branch').loc[tag]
    if x.shape!=(info.rows,53) or s.sha(x)!=info.sha256:
        raise ValueError('K771')
    return x


def load(tag):
    payload=gzip.decompress(path(tag).read_bytes())
    return check(tag,np.frombuffer(payload,dtype='<i8').reshape(-1,53))


def freeze():
    items={}
    original=s.branch
    def capture(tag,yr,panel,rows,out):
        original(tag,yr,panel,rows,out)
        items[tag]=rows
    s.branch=capture
    try:
        s.run(True)
    finally:
        s.branch=original
    assert items.keys()==cache621.ENDS.keys()
    for tag,x in items.items():
        payload=check(tag,x).tobytes()
        f=path(tag)
        if not f.exists():
            with f.open('xb') as g:
                g.write(gzip.compress(payload,compresslevel=2,mtime=0))
        assert np.array_equal(load(tag),x)
        print(tag,f.name,len(payload),s.sha(x))


if __name__=='__main__':
    freeze()
