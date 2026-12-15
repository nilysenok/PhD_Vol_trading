"""K766. Audit local reversals of observed returns, with no forecast scoring."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from . import pair591 as p,queue746 as prev,cache621,queue762 as x,queue763 as r,screen762 as old,cache762

DIR=ROOT/'early_763'


def sha(x):
    return sha256(x.astype('<i8').tobytes()).hexdigest()


def counts(values,s):
    active=values.sum(axis=0)
    return int(values.any(axis=1).sum()),int((active>0).sum()),int(active.min())


def branch(tag,yr,panel,rows,out):
    base=cache762.load(tag)
    refs=pd.read_csv(old.DIR/'support.csv')
    refs=refs[refs.branch==tag]
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    names=sorted(panel.ticker.unique())
    out['files'].append(dict(branch=tag,rows=len(rows),sha256=sha(rows)))
    for (name,year),g in panel.groupby(['ticker',panel.date.dt.year]):
        x=rows[g.index]
        sums=x.sum(0)
        y=base[g.index]
        assert sums.tolist()==list(map(sum,zip(*x.tolist())))
        out['annual'].append(dict(branch=tag,ticker=name,year=year,days=len(g),
            local=y[:,2:5].sum(),common=y[:,7].sum(),**dict(zip(r.COLS,sums))))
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
        prior=r.x.query(f,base,s)
        assert refs[refs.block==str(b)].sha256.eq(sha(prior)).all()
        all_data=np.concatenate((prior,z),axis=-1)
        for signal in r.KEYS:
            for strong in (0,1):
                obs=r.geometry(all_data.reshape(-1,37),signal,strong)
                out['geometry'].append(dict(branch=tag,block=str(b),signal=signal,strong=strong,**obs))
        signals=all_data[:,:,[r.INDEX[k] for k in r.KEYS]]
        for h,archive in history.items():
            meta=prev.support(archive,start)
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
                if archive:
                    dates,_,tick,x=map(np.concatenate,zip(*archive))
                    nz=x[:,j]!=0
                    active=np.bincount(tick[nz],minlength=17)
                    days=len(np.unique(dates[nz]))
                    names_old=(active>0).sum()
                    low=active.min()
                recent,names_new,lo=counts((y>0)&(signals[...,j]!=0),s)
                ok=meta['days']>=22 and meta['names']==17 and days>=22 and names_old>=9 and personal>0 and names_new>=9
                out['support'].append(dict(branch=tag,block=str(b),h=h,signal=key,**meta,
                    old_days=days,old_names=names_old,old_min=low,personal=personal,new_days=recent,
                    new_names=names_new,new_min=lo,active=int(ok),strict=int(ok and low>0 and lo>0),
                    sha256=sha(z)))
            mask=prev.trainmask(names,y,v)
            d,i=np.where(mask)
            archive.append((s[d],v[mask],i,signals[mask]))


def gates(a,g):
    for (tag,h),df in a.groupby(['branch','h']):
        status=df.pivot(index='block',columns='signal',values='strict').astype(bool)
        for signal in 'xvr':
            pair=[signal,'p'+signal]
            geom=g[(g.branch==tag)&g.signal.isin(pair)]
            assert geom.groupby('block').size().eq(4).all()
            ok=(geom['rank']==geom.without+1)&(geom.rms>1.e-6)
            win=status[pair].all(axis=1)&ok.groupby(geom.block).all()
            b=win.index.str.contains('Q')
            wins=win[b].sum()
            outer=win[~b].item()
            yield dict(branch=tag,h=h,signal=signal,wins=wins,outer=int(outer),passed=int(wins*4>=b.sum()*3 and outer))


def run(check):
    guard(762,check,763)
    r.mp.dps=72
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue763.py'],check=True)
    out=dict(files=[],annual=[],geometry=[],support=[])
    for key,expected in [('files','1d26d783cec9590eea7a2adee80f2ae12534a07424095db84edbf26d5112f489'),('support','3cc358a6a6a736997a617ce7022f63ffb5342561cae7f986f80739707fe861fe')]:
        assert sha256((old.DIR/(key+'.csv')).read_bytes()).hexdigest()==expected
    prior=None
    for tag,yr in cache621.ENDS.items():
        frame,inputs=old.read(f'{yr}-12-31')
        np.testing.assert_array_equal(r.x.records(frame,inputs),cache762.load(tag))
        matrix=r.records(frame,inputs)
        if prior is not None:
            np.testing.assert_array_equal(matrix[frame.date.dt.year<=2016],prior)
        prior=matrix
        branch(tag,yr,frame,matrix,out)
        print(tag,sha(matrix),flush=True)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    result['gate']=pd.DataFrame(gates(result['support'],result['geometry']))
    assert [len(x) for x in result.values()]==[2,136,216,324,18]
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
