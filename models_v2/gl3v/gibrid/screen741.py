"""K744. Inspect development designs. Never evaluate predictions."""
import sys
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen686 import blocks
from . import queue687 as prev,queue740 as g,queue741 as audit,cache621,pair591 as p

DIR=ROOT/'early_741'


def table(key,checksum):
    path=ROOT/'early_740'/(key+'.csv')
    if sha256(path.read_bytes()).hexdigest()!=checksum:
        raise ValueError(key)
    return pd.read_csv(path,dtype={'block':str},float_precision='round_trip')


def prepare(tag,yr,data,out,reference,masks,support):
    panel=prev.source(f'{yr}-12-31')
    names=sorted(panel.ticker.unique())
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    grid=axis
    path=ROOT/'early_592'/'params.csv'
    if sha256(path.read_bytes()).hexdigest()!='c8a10cdd5ca888e238977e98e319dd30eb41708a410c341473fe4c385e8d5a0a':
        raise ValueError('params')
    params=pd.read_csv(path,float_precision='round_trip',dtype={'block':str})
    archive={h:[] for h in prev.H}
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        sub=panel[panel.date<=pd.Timestamp(end)]
        par=params[params.branch.eq(tag)&params.block.eq(str(b))]
        raw=g.replay(sub,names,start,s,par)
        inputs=g.positions(sub,names,s,raw,grid)
        ready,measures,numbers,donors=inputs
        key=dict(branch=tag,block=str(b))
        assert sha256(donors.astype('<u4').tobytes()).hexdigest()==masks.loc[(tag,str(b)),'sha256']
        for ix in [0,len(s)-1]:
            prefix=sub[sub.date<pd.Timestamp(s[ix])]
            short=g.replay(prefix,names,start,s[[ix]],par)
            stop=grid.searchsorted(s[ix])
            for new,original in zip(g.positions(prefix,names,s[[ix]],short,grid[:stop]),inputs):
                np.testing.assert_array_equal(new,original[[ix]])
            for i,(new,original) in enumerate(zip(short,raw)):
                expected=original[:,[ix]] if i==0 else original if i<=2 else original[[ix]]
                np.testing.assert_array_equal(new,expected)
        key=dict(branch=tag,block=str(b))
        for h in prev.H:
            base=data[tag,h,str(b)]
            features=g.features(raw,h,base)
            x=g.signals(raw,inputs,base['XP'],h)
            par=reference.loc[(tag,str(b),h)].loc[list(audit.RULES)]
            audit.measure(archive[h],start,x,ready,par,dict(**key,h=h),out)
            result=out['summary'][-1]
            prior=support.loc[(tag,str(b),h)]
            assert result['active']==prior.active and result['T']==prior.training_days
            if str(b)!=str(yr):
                y,v=p.labels(sub,s,names,h)
                mask=ready&g.admissible(names,y,v)
                i,j=np.where(mask)
                archive[h].append((s[i],v[mask],1./mask.sum(1)[i],j,x[mask]))


def run(check):
    guard(741,check,741)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue740.py',
                    'tests/gl3v_gibrid/test_queue741.py'],check=True)
    ref=table('params','cc31ecf5231125c0777030170f69b941b8c1be44add0ceb6d06e4a046f53986a')
    masks=table('masks','bbf41bb575889e7e34c05a599e0f104be5a7204b204bef28b03cc2aeb92a0526')
    support=table('support','c8d9be6898af43a03926a67f061c1c98fc93cf80515c6c6e3272e2678baade38')
    keys=['branch','block']
    ref=ref.set_index(keys+['h','rule']).sort_index()
    out={k:[] for k in ('summary','spectrum','special','axes','pairs')}
    for tag,yr in cache621.ENDS.items():
        data,_=cache621.load(tag)
        prepare(tag,yr,data,out,ref,masks.set_index(keys),support.set_index(keys+['h']))
    assert len(out['summary'])==54 and len(out['special'])==2
    DIR.mkdir(exist_ok=True)
    for k,records in out.items():
        a=pd.DataFrame(records)
        twin=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(twin.drop_duplicates())*2==len(twin)
        payload=a.to_csv(index=False).encode()
        path=DIR/(k+'.csv')
        if check:
            assert path.read_bytes()==payload
        else:
            with path.open('xb') as f:
                f.write(payload)
        print(k,len(records),sha256(payload).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
