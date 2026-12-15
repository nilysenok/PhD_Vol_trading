"""K768. Profile angular moments, with no forecast scoring."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen762 import read
from .screen686 import blocks
from . import pair591 as p,queue746 as prev,cache621,queue765 as r

DIR=ROOT/'early_765'


def sha(x):
    return sha256(x.astype('<i8').tobytes()).hexdigest()


def counts(values,s):
    active=values.sum(axis=0)
    return int(values.any(axis=1).sum()),int((active>0).sum()),int(active.min())


def branch(tag,yr,panel,rows,out):
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    names=sorted(panel.ticker.unique())
    out['files'].append(dict(branch=tag,rows=len(rows),sha256=sha(rows)))
    for (name,year),g in panel.groupby(['ticker',panel.date.dt.year]):
        x=rows[g.index]
        sums=x.sum(0)
        assert sums.tolist()==list(map(sum,zip(*x.tolist())))
        c,d=x[:,5].astype(object),x[:,6].astype(object)
        seen=x[:,0]>0
        out['annual'].append(dict(branch=tag,ticker=name,year=year,days=len(g),
            local=seen.sum(),complete=(x[:,0]==24).sum(),common=(x[:,2]>=9).sum(),weighted=x[:,1].sum(),
            nl=(x[:,7]!=0).sum(),ns=(x[:,25]!=0).sum(),nw=(x[:,12]!=0).sum(),
            positive=(x[:,7]>0).sum(),above=((d>c)&seen).sum(),below=((d*r.U<c*c)&seen).sum(),
            **dict(zip(r.NAMES,sums))))
    history={h:[] for h in (1,5,22)}
    bases,_=cache621.load(tag)
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        f=panel[panel.date<=pd.Timestamp(end)]
        z=r.query(f,rows,s)
        for t in (0,len(s)-1):
            short=panel[panel.date<pd.Timestamp(s[t])]
            small=short.reset_index(drop=True)
            test=r.query(small,rows[short.index],s[[t]])
            np.testing.assert_array_equal(test,z[[t]])
        for h,old in history.items():
            meta=prev.support(old,start)
            y,v=p.labels(f,s,names,h)
            assert bases[tag,h,str(b)]['XP'].shape==y.shape
            for i,name in enumerate(names):
                d=f[f.ticker==name].date.to_numpy('datetime64[D]')
                ix=d.searchsorted(s)
                use=(ix+h<len(d))&(s==d[ix.clip(max=len(d)-1)])
                assert np.array_equal(use,~np.isnat(v[:,i]))
                assert np.array_equal(d[ix[use]+h],v[use,i])
            personal=int((y>0).sum(0).min())
            for j,key in enumerate(r.KEYS):
                days=names_old=low=0
                if old:
                    dates,_,tick,x=map(np.concatenate,zip(*old))
                    nz=x[:,j]!=0
                    active=np.bincount(tick[nz],minlength=17)
                    days=len(np.unique(dates[nz]))
                    names_old=(active>0).sum()
                    low=active.min()
                recent,names_new,lo=counts((y>0)&(z[...,r.POS[j]]!=0),s)
                ok=meta['days']>=22 and meta['names']==17 and days>=22 and names_old>=9 and personal>0 and names_new>=9
                out['support'].append(dict(branch=tag,block=str(b),h=h,signal=key,**meta,
                    old_days=days,old_names=names_old,old_min=low,personal=personal,new_days=recent,
                    new_names=names_new,new_min=lo,active=int(ok),strict=int(ok and low>0 and lo>0),
                    sha256=sha(z)))
            mask=prev.trainmask(names,y,v)
            d,i=np.where(mask)
            old.append((s[d],v[mask],i,z[...,r.POS][mask]))


def gates(a):
    for (tag,h,key),df in a.groupby(['branch','h','signal']):
        b=df.block.str.contains('Q')
        record=dict(branch=tag,h=h,signal=key)
        for field,prefix in [('active',''),('strict','f')]:
            wins=df.loc[b,field].sum()
            outer=df.loc[~b,field].item()
            record[prefix+'wins']=wins
            record[prefix+'outer']=outer
            record[prefix+'passed']=int(wins*4>=b.sum()*3 and outer)
        yield record


def run(check):
    guard(765,check,765)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue765.py'],check=True)
    out=dict(files=[],annual=[],support=[])
    prior=None
    for tag,yr in cache621.ENDS.items():
        frame,inputs=read(f'{yr}-12-31')
        matrix=r.records(frame,inputs)
        if prior is not None:
            np.testing.assert_array_equal(matrix[frame.date.dt.year<=2016],prior)
        prior=matrix
        branch(tag,yr,frame,matrix,out)
        print(tag,sha(matrix),flush=True)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    result['gate']=pd.DataFrame(gates(result['support']))
    assert [len(x) for x in result.values()]==[2,136,162,18]
    same=result['support'].loc[lambda a:a.block.str.startswith('2015Q')].drop(columns='branch')
    assert len(same.drop_duplicates())*2==len(same)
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
