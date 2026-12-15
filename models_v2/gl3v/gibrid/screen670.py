"""K673. Freeze --freeze before enabling --attribute in a distinct step."""
import gzip
from hashlib import sha256
import sys
import subprocess
import numpy as np
import pandas as pd
from . import pair591 as p, cache621, queue669 as old, queue670 as q
from .screen591 import ROOT,guard,N,source
from .screen614 import validate
from .screen669 import blocks,DIR as PRIOR

DIR=ROOT/'early_670'
H=(1,5,22)
KEY=['branch','block','h']
INDEX=KEY+['rule']
COLS=INDEX+['days','sha256']


def digest(a):
    return sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()


def prices(tag):
    ledger=pd.read_csv(cache621.DIR/'ledger.csv',usecols=COLS,dtype={'block':str})
    ledger=ledger[ledger.branch.eq(tag)&ledger.rule.isin(cache621.PARENTS)]
    packet=gzip.decompress(cache621.target(tag).read_bytes())
    validate(packet,ledger)
    out={}
    pos=0
    for r in ledger.itertuples():
        if r.rule=='XP':
            out[r.block,r.h]=np.frombuffer(packet,dtype='<f8',count=N*r.days,offset=pos).reshape(-1,N)
        pos+=8*N*r.days
    if len(out)!=len(blocks(cache621.ENDS[tag]))*3:
        raise ValueError('XP keys')
    return out


def restore(features,j,param,f,names,cut):
    a=param.set_index('ticker',verify_integrity=True).loc[names]
    if len(param)!=N or any(a[c].nunique()!=1 for c in ('days','scale','theta')):
        raise ValueError('parameter keys')
    if (pd.to_datetime(a['last']).dropna()>=pd.Timestamp(cut)).any():
        raise ValueError('late fit')
    b=np.zeros_like(f)
    if a.days.iloc[0]>=22:
        use=old.ready(features,j)&a.varying.to_numpy(bool)
        z=features[:,:,26+j*12]-a.center.to_numpy()
        b=np.where(use,a.theta.iloc[0]*(z/a.scale.iloc[0]),0.)
    return f/(1.+np.clip(b,-.5,.5))


def freeze():
    if DIR.exists():
        raise FileExistsError(DIR)
    ledger=pd.read_csv(PRIOR/'ledger.csv',usecols=COLS,dtype={'block':str}).set_index(INDEX,verify_integrity=True)
    fx=pd.read_csv(PRIOR/'features.csv').set_index(KEY,verify_integrity=True)
    prm=pd.read_csv(PRIOR/'params.csv',float_precision='round_trip',dtype={'block':str}).set_index(INDEX).sort_index()
    dates=pd.read_csv(PRIOR/'dates.csv',dtype={'block':str}).set_index(KEY[:2]).sort_index()
    rows=[]
    stream=bytearray()
    for tag,yr in cache621.ENDS.items():
        xp=prices(tag)
        panel,axis,raw=old.panel_data(f'{yr}-12-31')
        names=sorted(panel.ticker.unique())
        for block in blocks(yr):
            cut,end=np.datetime64(block.start_time,'D'),np.datetime64(block.end_time,'D')
            days=axis[(axis>=cut)&(axis<=end)]
            b=str(block)
            for h in H:
                k=tag,b,h
                x,d,net,_=old.extract(axis,raw,names,days,cut,h)
                np.testing.assert_array_equal(dates.loc[(tag,b)].to_numpy(),np.column_stack([days,d]).astype(str))
                if digest(old.pack19(x))!=fx.loc[k,'sha256']:
                    raise ValueError('features')
                f=xp[b,h]
                if digest(f)!=ledger.loc[k+('XP',),'sha256']:
                    raise ValueError('anchor')
                n=net[2][:,:,1]*1.e-12
                T,repl=q.bridges(f,*(xp[b,j] for j in H if j!=h),n)
                gs=[]
                for j,rule in enumerate(q.RULES):
                    g=restore(x,j,prm.loc[k+(rule,)],f,names,cut)
                    ref=ledger.loc[k+(rule,)]
                    if ref.days!=len(days) or digest(g)!=ref.sha256 or ((n<=0.)&(g!=f)).any():
                        raise ValueError(('K672',k,rule))
                    gs.append(g)
                mat=np.concatenate((np.stack(gs,axis=2),T),axis=2)
                rows.append(dict(branch=tag,block=b,h=h,days=len(days),sha256=digest(mat),
                                 replace_sha=digest(repl),xp_sha=digest(f)))
                stream.extend(np.ascontiguousarray(mat,dtype='<f8').tobytes())
    frame=pd.DataFrame(rows)
    if len(rows)!=54 or frame.duplicated(KEY).any():
        raise ValueError('coverage')
    validate(stream,frame,6)
    DIR.mkdir()
    with (DIR/'frozen.bin.gz').open('xb') as file:
        file.write(gzip.compress(bytes(stream),mtime=0))
    frame.to_csv(DIR/'frozen.csv',index=False,mode='x')
    print('K673 frozen',len(rows),sha256(stream).hexdigest())


if __name__=='__main__':
    guard(669,False,670)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue670.py'],check=True)
    if sys.argv[1:]==['--freeze']:
        freeze()
    else:
        raise ValueError('freeze only')
