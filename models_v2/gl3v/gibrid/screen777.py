"""K780. Audit of information arrival without a new scored prediction."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from .screen774 import sha
from . import pair591 as p,queue746 as prev,cache621,queue777 as r

DIR=ROOT/'early_777'


def inputs(tag,yr):
    panel=source(f'{yr}-12-31')
    names=sorted(panel.ticker.unique())
    z=panel.pivot(index='date',columns='ticker',values='rv')[names]
    z=z[z.index.year>=2015]
    dates=z.index.to_numpy('datetime64[D]')
    base,_=cache621.load(tag)
    def get(h,k):
        return np.concatenate([base[tag,h,str(b)][k] for b in blocks(yr)])
    issue=np.stack([get(1,'B')]+[get(h,'XP') for h in r.H],axis=-1)
    for h in r.H:
        np.testing.assert_array_equal(issue[:,:,0],get(h,'B'))
    np.testing.assert_array_equal(issue[:,:,0],p.query(panel,dates,names)['B'])
    assert np.isfinite(issue).all() and (issue>0).all()
    return panel,names,dates,z.to_numpy(float),issue


def describe(dates,rv,names,t,issued,x):
    for j,name in enumerate(names):
        w=x[:,j]
        sums=w.sum(0)
        ix,ok,_=r.receipts(dates[:t],name,rv[:t,j],issued[:t,j])
        span={}
        for h in r.H:
            s=r.keys(len(ix),ok,h)
            span['first'+str(h)]=str(dates[ix[min(s)]]) if s else ''
            span['last'+str(h)]=str(dates[ix[max(s)]]) if s else ''
        yield dict(ticker=name,days=len(w),**{'v'+str(k):a for k,a in enumerate(sums)},
                   both=((w[:,6]==21)&(w[:,10]==21)).sum(),fresh=(w[:,9]>0).sum(),**span)


def gates(data):
    for (tag,h,k),df in data.groupby(['branch','h','signal']):
        q=df.block.str.contains('Q')
        wins=df.loc[q,'active'].sum()
        outer=df.loc[~q,'active'].item()
        yield dict(branch=tag,h=h,signal=k,wins=wins,outer=outer,passed=int(wins*4>=q.sum()*3 and outer))


def branch(tag,yr,out):
    frame,names,dates,rv,issue=inputs(tag,yr)
    clocks,rows=r.build(dates,names,rv,issue,range(len(dates)))
    out['files'].append(dict(branch=tag,days=len(dates),
        issued=sha256(issue.astype('<f8').tobytes()).hexdigest(),receipts=sha(rows)))
    history={h:[] for h in r.H}
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        at=np.flatnonzero((dates>=start)&(dates<=end))
        s=dates[at]
        x=clocks[at]
        code=sha(x)
        for t in (at[0],at[-1]):
            test,small=r.build(dates[:t],names,rv[:t],issue[:t],[t])
            np.testing.assert_array_equal(test[0],clocks[t])
            np.testing.assert_array_equal(small,rows[:t])
        for record in describe(dates,rv,names,at[-1],issue,x):
            out['clock'].append(dict(branch=tag,block=str(b),**record))
        flags=r.flags(x)
        f=frame[frame.date<=pd.Timestamp(end)]
        for h,old in history.items():
            meta=prev.support(old,start)
            y,v=p.labels(f,s,names,h)
            for i,name in enumerate(names):
                d=f[f.ticker==name].date.to_numpy('datetime64[D]')
                ix=d.searchsorted(s)
                use=(ix+h<len(d))&(s==d[ix.clip(max=len(d)-1)])
                assert np.array_equal(use,~np.isnat(v[:,i]))
                assert np.array_equal(d[ix[use]+h],v[use,i])
            for j,k in enumerate(r.KEYS):
                days=names_old=low=0
                if old:
                    d,_,tick,g=map(np.concatenate,zip(*old))
                    nz=g[:,j]
                    active=np.bincount(tick[nz],minlength=17)
                    days=len(np.unique(d[nz]))
                    names_old=(active>0).sum()
                    low=active.min()
                recent,names_new,lo=r.coverage((y>0)&flags[...,j])
                ok=days>=22 and min(names_old,names_new)==17
                out['support'].append(dict(branch=tag,block=str(b),h=h,signal=k,**meta,
                    old_days=days,old_names=names_old,old_min=low,new_days=recent,
                    new_names=names_new,new_min=lo,active=int(ok),sha256=code))
            if str(b)!=str(yr):
                mask=prev.trainmask(names,y,v)
                d,i=np.where(mask)
                old.append((s[d],v[mask],i,flags[mask]))
        print(tag,b,flush=True)
    return dates,issue,clocks,rows


def run(check):
    guard(777,check,777)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue777.py'],check=True)
    out=dict(files=[],clock=[],support=[])
    prior=None
    for tag,yr in cache621.ENDS.items():
        data=branch(tag,yr,out)
        if prior is not None:
            n=len(prior[0])
            m=prior[0].searchsorted(np.datetime64('2016-01-01'))
            for old,new in zip(prior,data):
                np.testing.assert_array_equal(old[:m],new[:m])
            np.testing.assert_array_equal(prior[0],data[0][:n])
            np.testing.assert_array_equal(prior[2][:,:,:14],data[2][:n,:,:14])
            np.testing.assert_array_equal(prior[3][:,:,0],data[3][:n,:,0])
        prior=data
    result={k:pd.DataFrame(v) for k,v in out.items()}
    result['gate']=pd.DataFrame(gates(result['support']))
    assert [len(x) for x in result.values()]==[2,306,162,18]
    for k in ('clock','support'):
        same=result[k].loc[lambda a:a.block.str.startswith('2015Q')].drop(columns='branch')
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
