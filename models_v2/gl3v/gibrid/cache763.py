"""Persist K766 daily matrices only after reproducing the complete audit."""
from pathlib import Path
from hashlib import sha256
import gzip
import pandas as pd
import numpy as np
from . import screen763 as s,queue763 as r,cache621

VERSION=sha256(Path(s.__file__).read_bytes()+Path(r.__file__).read_bytes()+
               (s.ROOT/'early_762'/'files.csv').read_bytes()+Path(r.x.__file__).read_bytes()+
               (s.ROOT/'kartochki/K766_krug763.md').read_bytes()+
               (r.x.a.OUT/'sources.csv').read_bytes()).hexdigest()


def path(tag):
    return s.ROOT/'g006'/'cache'/f'K766_{cache621.ENDS[tag]}_{VERSION}.gz'


def check(tag,x):
    info=pd.read_csv(s.DIR/'files.csv').set_index('branch').loc[tag]
    if x.shape!=(info.rows,16) or s.sha(x)!=info.sha256:
        raise ValueError('K766')
    return x


def load(tag):
    payload=gzip.decompress(path(tag).read_bytes())
    return check(tag,np.frombuffer(payload,dtype='<i8').reshape(-1,16))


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
