"""K726. Read the physically recovered and signed parent stream."""
from hashlib import sha256
import sys
import subprocess
import numpy as np
import pandas as pd
from . import pair591 as p, queue723 as g
from .screen591 import ROOT,guard,source,metrics
from .screen686 import blocks
from .cache621 import ENDS

ARCH=ROOT/'early_722'
DIR=ROOT/'early_723'
PACKET='005f9ec1a50d5cea7a74112f24fccc97b1cfceb15ef6d575108f56f62098dacd'
LEDGER='fc160bfbae4042cb01b08309c1b32ba1763d00d5484e8a851689caba062d8150'


def archive():
    path=ARCH/'ledger.csv'
    if sha256(path.read_bytes()).hexdigest()!=LEDGER:
        raise ValueError('ledger')
    packet=subprocess.check_output([sys.executable,'-W','error','-m',
        'models_v2.gl3v.gibrid.screen722','--check','--release','--stream'])
    if sha256(packet).hexdigest()!=PACKET:
        raise ValueError('packet')
    cursor=0
    pairs={}
    for row in pd.read_csv(path,dtype={'block':str},float_precision='round_trip').itertuples():
        size=row.days*17*8
        data=packet[cursor:cursor+size]
        if sha256(data).hexdigest()!=row.sha256:
            raise ValueError('slice')
        cursor+=size
        key=(row.branch,row.block,row.h,row.rule)
        if key in pairs:
            raise ValueError('repeated')
        pairs[key]=np.frombuffer(data,dtype='<f8').reshape(-1,17),row
    if cursor!=len(packet) or len(pairs)!=1242:
        raise ValueError('size')
    return pairs


def run(check):
    guard(723,check,723)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue723.py'],check=True)
    data=archive()
    parts,profiles=[],[]
    for tag,yr in ENDS.items():
        panel=source(f'{yr}-12-31')
        names=sorted(panel.ticker.unique())
        axis=np.unique(panel.date.to_numpy('datetime64[D]'))
        for b in blocks(yr):
            end=np.datetime64(b.end_time,'D')
            s=axis[(axis>=np.datetime64(b.start_time,'D'))&(axis<=end)]
            sub=panel[panel.date<=pd.Timestamp(end)]
            t=p.query(sub,s,names)['t']
            for ix in [0,-1]:
                prefix=sub[sub.date<pd.Timestamp(s[ix])]
                np.testing.assert_array_equal(p.query(prefix,s[[ix]],names)['t'][0],t[ix])
            for h in (1,5,22):
                y,v=p.labels(sub,s,names,h)
                f,old=data[tag,str(b),h,'XP']
                for rule in ('AT','BT','CT'):
                    price,new=data[tag,str(b),h,rule]
                    rows,info=g.slices(y,f,price,names,s,t,v,str(b)==str(yr))
                    for pred,ref in [(f,old),(price,new)]:
                        for k,val in metrics(y,pred)[1].items():
                            if val!=getattr(ref,k):
                                raise ValueError((k,val,getattr(ref,k)))
                    target=np.array([old.loss-new.loss,old.mae-new.mae,old.rmse-new.rmse])
                    for dim in set(r['axis'] for r in rows):
                        selected=[r for r in rows if r['axis']==dim]
                        assert sum(r['n'] for r in selected)==old.n
                        got=[sum(r[k] for r in selected) for k in ['q','mae','rmse']]
                        np.testing.assert_allclose(got,target,rtol=0,atol=1.e-11)
                    key=dict(branch=tag,block=str(b),h=h,rule=rule)
                    parts.extend(dict(**key,**r) for r in rows)
                    profiles.extend(dict(**key,**r) for r in info)
    if len(profiles)!=18*3*3*17:
        raise ValueError('support')
    DIR.mkdir(exist_ok=True)
    for k,out in [('parts',parts),('profile',profiles)]:
        path=DIR/(k+'.csv')
        payload=pd.DataFrame(out).to_csv(index=False).encode()
        if check:
            if path.read_bytes()!=payload:
                raise ValueError(k)
        else:
            with path.open('xb') as f0:
                f0.write(payload)
        print(k,len(out),sha256(payload).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
