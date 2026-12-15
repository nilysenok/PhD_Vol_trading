"""Store verified K762 feature bytes during a full, uncached self-check."""
from hashlib import sha256
from pathlib import Path
import gzip
import pandas as pd
import numpy as np
from . import screen759 as s,queue759 as r,cache621

VERSION=sha256(Path(r.__file__).read_bytes()+Path(s.__file__).read_bytes()+
               (s.ROOT/'kartochki/K762_krug759.md').read_bytes()).hexdigest()


def path(tag):
    return s.ROOT/'g006'/'cache'/f'K762_{cache621.ENDS[tag]}_{VERSION}.gz'


def check(tag,support,blocks):
    meta=support[support.branch==tag]
    assert len(meta)==len(blocks)
    data={}
    for row,(h,x) in zip(meta.itertuples(),blocks):
        if h!=row.h or s.signature(x)!=row.sha256 or x.shape!=(row.n//17,17,9):
            raise ValueError((tag,row.block,row.h))
        data[row.block,h]=x
    return data


def load(tag,support):
    payload=gzip.decompress(path(tag).read_bytes())
    pos=0
    values=[]
    for row in support.loc[support.branch==tag].itertuples():
        end=pos+row.n*9*8
        values.append((row.h,np.frombuffer(payload[pos:end],dtype='<i8').reshape(-1,17,9)))
        pos=end
    if pos!=len(payload):
        raise ValueError('extra bytes')
    return check(tag,support,values)


def freeze():
    blocks=[]
    calculate=r.matrix
    def capture(raw,h):
        x=calculate(raw,h)
        blocks.append((h,x))
        return x
    r.matrix=capture
    try:
        s.run(True)
    finally:
        r.matrix=calculate
    support=pd.read_csv(s.DIR/'support.csv')
    pos=0
    for tag in cache621.ENDS:
        end=pos+sum(support.branch==tag)
        check(tag,support,blocks[pos:end])
        payload=b''.join(x.astype('<i8').tobytes() for h,x in blocks[pos:end])
        target=path(tag)
        if not target.exists():
            with target.open('xb') as f:
                f.write(gzip.compress(payload,compresslevel=2,mtime=0))
        assert gzip.decompress(target.read_bytes())==payload
        print(tag,target.name,len(load(tag,support)),len(payload),sha256(payload).hexdigest())
        pos=end
    assert len(blocks)==pos


if __name__=='__main__':
    freeze()
