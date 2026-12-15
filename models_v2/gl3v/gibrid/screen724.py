"""K727. A diagnostic on past errors, with no price releases."""
from hashlib import sha256
import subprocess
import sys
import os
import numpy as np
import pandas as pd
from . import queue724 as g, queue687 as prev,cache621
from .screen686 import blocks
from .screen591 import ROOT,guard,source

DIR=ROOT/'early_724'


def stats(tag,yr,panel,archive,rows):
    names=sorted(panel.ticker.unique())
    days=np.unique(panel.date.to_numpy('datetime64[D]'))
    days=days[days>=np.datetime64('2015-01-01')]
    xp=np.concatenate([np.stack([archive[tag,h,str(b)]['XP'] for h in g.H],2)
                       for b in blocks(yr)])
    raw=g.windows(panel,names,days,xp,days)
    r,m,async_u,composition,dates,u,masks,unequal=raw
    info=g.summaries(r,m)
    values=list(g.signals(info))
    past=days[np.maximum(u,0)]
    if not np.all((u<0)|(past<dates[:,:,None,:])):
        raise ValueError('bad timing')
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        before=days<start
        ask=(~before)&(days<=end)
        for ix in np.flatnonzero(ask)[[0,-1]]:
            short=panel[panel.date<pd.Timestamp(days[ix])]
            sliced=g.windows(short,names,days[:ix],xp[:ix],days[[ix]])
            for original,new in zip(raw,sliced):
                np.testing.assert_array_equal(original[[ix]],new)
        v,_=prev.calendar(panel,names,days[before],start,False)
        for code,fields in values:
            for j,h in enumerate(g.H):
                ok=fields['active'][before,:,j]&~np.isnat(v[:,:,j])
                nt=len(np.unique(v[:,:,j][ok]))
                no=ok.any(1).sum()
                for i,name in enumerate(names):
                    z={k:a[ask,i,j] for k,a in fields.items()}
                    valid=z['ready']
                    data=z['value'][valid]
                    counts={k:w.sum() for k,w in z.items() if w.dtype==bool}
                    counts['async_u']=int(np.sum(valid&async_u[ask,i,j])) if code=='A' else 0
                    counts['peer_u']=int(np.sum(valid&unequal[ask,i,j])) if code=='A' else 0
                    counts['composition']=int(np.sum(valid&composition[ask,i,j])) if code=='A' else 0
                    rows.append(dict(branch=tag,block=str(b),h=h,signal=code,ticker=name,
                        requests=len(valid),**counts,
                        impact=z['impact'][valid].max() if len(data) else None,
                        mean=data.mean() if len(data) else None,
                        absolute=abs(data).mean() if len(data) else None,
                        training=ok[:,i].sum(),origins=no,targets=nt))
    dv=np.broadcast_to(dates[:,:,None,:],r.shape).astype('int64')
    return np.concatenate([dv,r,m,masks,async_u[...,None],composition[...,None],
                           info,values[1][1]['value'][...,None]],axis=-1).astype('<f8').tobytes()


def gates(table):
    for (tag,h,code),group in table.groupby(['branch','h','signal']):
        b=group.groupby('block')[['training','origins','targets','active']].min()
        ready=(b.training>=2)&(b.origins>=22)&(b.targets>=22)&(b.active>0)
        q=b.index.str.contains('Q')
        n=q.sum()
        wins=ready[q].sum()
        outer=int(ready[~q].item())
        yield dict(branch=tag,h=h,signal=code,n=n,wins=wins,outer=outer,
                   passed=int(outer and wins*4>=n*3))


def run(check):
    guard(723,check,724)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue724.py'],check=True)
    rows=[]
    packets=[]
    for tag,yr in cache621.ENDS.items():
        data,_=cache621.load(tag)
        packet=stats(tag,yr,source(f'{yr}-12-31'),data,rows)
        packets.append(packet)
    t=pd.DataFrame(rows)
    gate=pd.DataFrame(gates(t))
    if len(t)!=2754 or len(gate)!=18:
        raise ValueError('shape')
    packet=b''.join(packets)
    if len(packet)!=25670*3*106*8:
        raise ValueError('size')
    print(gate)
    files={'summary.csv':t.to_csv(index=False).encode(),'gate.csv':gate.to_csv(index=False).encode(),
           'storage.txt':f'<f8 C {len(packet)} {sha256(packet).hexdigest()}\n'.encode()}
    DIR.mkdir(exist_ok=True)
    for k,data in files.items():
        path=DIR/k
        if check:
            if path.read_bytes()!=data:
                raise ValueError(k)
        else:
            with path.open('xb') as f0:
                f0.write(data)
        print(k,sha256(data).hexdigest())
    return packet


if __name__=='__main__':
    if '--stream' in sys.argv:
        if '--check' not in sys.argv:
            raise ValueError('check first')
        with os.fdopen(os.dup(1),'wb') as out:
            os.dup2(2,1)
            out.write(run(True))
    else:
        run('--check' in sys.argv)
