"""Immutable K786 features, one file per original branch and block."""
from hashlib import sha256
from pathlib import Path
import gzip
import json
import numpy as np
from . import queue783
from .screen591 import ROOT

FILE=ROOT/'early_783'/'support.csv'
CODE='19436c0d7b4e3b22e701ac222d102100a268ee665f50f3eab5b995df805d5221'
TABLE='74f8cc6758c6585f74913054fcd01e5bf688f11bf13bc054bf3b79eecb276525'


def digest(data):
    return sha256(data).hexdigest()


def key(tag,block,h,names,dates,checksum):
    recipe=['K786-v1','S01 K594 K621',CODE,TABLE,tag,str(block),int(h),list(names),
            str(dates[0]),str(dates[-1]),digest(dates.astype('<M8[D]').tobytes()),
            'rv < s, xp <= s',checksum]
    return digest(json.dumps(recipe,separators=(',',':')).encode())


def read(path,checksum,n):
    raw=gzip.decompress(path.read_bytes())
    if digest(raw)!=checksum or len(raw)!=n*17*5*8:
        raise ValueError('checksum or dimensions')
    return np.frombuffer(raw,'<i8').reshape(n,17,5)


def load(path,tag,block,h,dates,names,rv,base,xp,idx,meta,create=False):
    if digest(Path(queue783.__file__).read_bytes())!=CODE or digest(FILE.read_bytes())!=TABLE:
        raise ValueError('registry changed')
    if meta.branch!=tag or meta.block!=str(block) or meta.h!=h:
        raise ValueError('wrong branch')
    idx=np.asarray(idx)
    code=key(tag,block,h,names,dates[idx],meta.sha256)
    dst=path/(code+'.gz')
    if create:
        z=queue783.signals(dates,names,rv,base,xp,idx)
        if digest(z.tobytes())!=meta.sha256:
            raise ValueError('source replay')
        with dst.open('xb') as f:
            f.write(gzip.compress(z.tobytes(),mtime=0))
    values=read(dst,meta.sha256,len(idx))
    for k in (0,-1):
        s=idx[k]
        current=queue783.signals(dates[:s],names,rv[:s],base[:s],xp[:s+1],[s])
        np.testing.assert_array_equal(values[k],current[0])
    return code,values


def build(check):
    import pandas as pd
    import subprocess
    import sys
    from .screen777 import inputs
    from .screen686 import blocks
    from . import cache621
    repo=ROOT.parents[2]
    if repo.name!='PhD_Vol_trading_gl3v_gibrid' or subprocess.check_output(
            ['git','branch','--show-current'],cwd=repo).strip()!=b'gl3-v-gibrid':
        raise ValueError('branch')
    for file in (Path(__file__),FILE,ROOT/'g006/knowledge/STORAGE783_PRE.md'):
        if subprocess.check_output(['git','show','HEAD:'+str(file.relative_to(repo))],cwd=repo)!=file.read_bytes():
            raise ValueError('uncommitted source')
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
        'tests/gl3v_gibrid/test_queue783.py','tests/gl3v_gibrid/test_cache783.py'],check=True)
    table=pd.read_csv(FILE)
    target=ROOT/'early_783'/'cache'
    if not check:
        target.mkdir()
    lines=[]
    for tag,yr in cache621.ENDS.items():
        _,names,dates,rv,issue=inputs(tag,yr)
        for j,h in enumerate((1,5,22),1):
            for b in blocks(yr):
                start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
                idx=np.flatnonzero((dates>=start)&(dates<=end))
                info=table[(table.branch==tag)&(table.block==str(b))&(table.h==h)]
                assert len(info)==1
                code,values=load(target,tag,b,h,dates,names,rv,issue[:,:,0],issue[:,:,j],
                                 idx,info.iloc[0],not check)
                lines.append([tag,str(b),h,code,digest(values.tobytes())])
        print(tag,flush=True)
    assert len(set(q[3] for q in lines))==len(lines)==54
    content=pd.DataFrame(lines,columns=['branch','block','h','key','sha256']).to_csv(index=False).encode()
    file=ROOT/'early_783'/'index.csv'
    if check or file.exists():
        assert file.read_bytes()==content
    else:
        with file.open('xb') as f:
            f.write(content)
    print('K786',len(lines),digest(content))


if __name__=='__main__':
    import sys
    build('--check' in sys.argv)
