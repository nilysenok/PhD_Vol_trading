"""K762. Signed forecast inputs and geometry on the development prefixes."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from . import pair591 as p,queue759 as r,queue746 as prev,queue742 as g,cache621

DIR=ROOT/'early_759'


def signature(x):
    return sha256(x.astype('<i8').tobytes()).hexdigest()


def prepare(tag,yr,out):
    frame=source(f'{yr}-12-31')
    names=sorted(frame.ticker.unique())
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    data,_=cache621.load(tag)
    history={h:[[],[]] for h in (1,5,22)}
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        hist=[(*g.daily(panel[panel.ticker==i]),i=='IRAO') for i in names]
        raw=np.stack([r.window(d,x,s,ir) for d,x,ir in hist],axis=1)
        for t in (0,len(s)-1):
            prefix=np.stack([r.window(d[d<s[t]],x[d<s[t]],s[[t]],ir) for d,x,ir in hist],axis=1)
            assert np.array_equal(raw[[t]],prefix)
        count=(raw[:,:,:,0]>0).sum(-1)
        valid=count>0
        complete=count==44
        for h in history:
            key=dict(branch=tag,block=str(b),h=h)
            assert data[tag,h,str(b)]['XP'].shape==valid.shape
            z=r.matrix(raw,h)
            geo=list(r.geometry(z[valid]))
            for name,(rank,without,rms) in zip('NSVA',geo):
                out['geometry'].append(dict(**key,signal=name,rank=rank,without=without,rms=rms))
            out['means'].append(dict(**key,**dict(zip(r.FIELDS,z.sum(axis=(0,1))/(count.size*r.UNIT)))))
            status=all(rank==sub+1 and rms>1.e-6 for rank,sub,rms in geo)
            signs=np.sign(z[:,:,2])*np.sign(z[:,:,3])
            assert (z[:,:,6]>=z[:,:,4]).all()
            row=dict(**key,raw=signature(raw),sha256=signature(z),n=count.size,
                     full=complete.sum(),partial=(valid&~complete).sum(),missing=(~valid).sum(),
                     same=(signs>0).sum(),opposite=(signs<0).sum(),
                     greater=(z[:,:,6]>z[:,:,4]).sum(),less=(z[:,:,6]<z[:,:,4]).sum())
            y,v=p.labels(panel,s,names,h)
            for i,(d,_,_) in enumerate(hist):
                ix=d.searchsorted(s)
                use=(ix+h<len(d))&(s==d[ix.clip(max=len(d)-1)])
                assert np.array_equal(use,~np.isnat(v[:,i]))
                assert np.array_equal(d[ix[use]+h],v[use,i])
            flags=[]
            for prefix,gated,archive in zip(['','f'],[valid,complete],history[h]):
                fit=prev.support(archive,start)
                n=((y>0)&gated).sum(0).min()
                flags.append(int(status and fit['days']>=22 and fit['names']==17 and n>0))
                row[prefix+'days']=fit['days']
                row[prefix+'names']=fit['names']
                row[prefix+'personal']=n
                mask=prev.trainmask(names,y,v)&gated
                day,i=np.where(mask)
                archive.append((s[day],v[mask],i))
            out['support'].append(dict(**row,ready=flags[0],strict=flags[1]))
        print(tag,b,flush=True)


def gates(a):
    for (branch,h),b in a.groupby(['branch','h']):
        q=b.block.str.contains('Q')
        row=dict(branch=branch,h=h)
        for prefix,key in [('', 'ready'),('f','strict')]:
            wins=b.loc[q,key].sum()
            outer=b.loc[~q,key].item()
            row[prefix+'wins']=wins
            row[prefix+'outer']=outer
            row[prefix+'passed']=int(wins*4>=q.sum()*3 and outer)
        yield row


def run(check):
    guard(759,check,759)
    r.mp.dps=65
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue759.py'],check=True)
    out=dict(support=[],geometry=[],means=[])
    for tag,yr in cache621.ENDS.items():
        prepare(tag,yr,out)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    for a in result.values():
        sub=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(sub.drop_duplicates())*2==len(sub)
    result['gate']=pd.DataFrame(gates(result['support']))
    assert [len(x) for x in result.values()]==[54,216,54,6]
    DIR.mkdir(exist_ok=True)
    for k,a in result.items():
        payload=a.to_csv(index=False).encode()
        path=DIR/(k+'.csv')
        if check:
            assert path.read_bytes()==payload
        else:
            with path.open('xb') as f:
                f.write(payload)
        print(k,len(a),sha256(payload).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
