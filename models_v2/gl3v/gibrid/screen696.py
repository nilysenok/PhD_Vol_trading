"""K699. Restricted development years, calendar phase before outcomes."""
import sys
import subprocess
import numpy as np
import pandas as pd
from . import queue687 as prev, queue696 as g, cache621
from .screen591 import ROOT,guard,source
from .screen686 import blocks

DIR=ROOT/'early_696'


def year_slice(panel,yr,release):
    names=sorted(panel.ticker.unique())
    cut=np.datetime64(str(yr+1)+'-01-01','D')
    s=np.unique(panel.loc[panel.date.dt.year==yr,'date'].to_numpy('datetime64[D]'))
    v,y=prev.calendar(panel,names,s,cut,release)
    prefix=panel.loc[panel.date<pd.Timestamp(cut)].copy()
    a,b=prev.calendar(prefix,names,s,cut,release)
    np.testing.assert_array_equal(a,v)
    if release:
        np.testing.assert_array_equal(y,b)
    take=~np.isnat(v).any((1,2))
    if take.sum()<22 or len(names)!=17:
        raise ValueError('coverage')
    v=v[take]
    info=dict(requests=len(s),complete=take.sum(),first=str(s[take][0]),last=str(s[take][-1]),
              vmax=str(v.max()),split=(v!=v[:,:1]).any((1,2)).sum())
    return names,info,take,v,y[take] if release else None


def build(release):
    out={k:[] for k in ['coverage','profiles','changes','summary']}
    for tag,end in cache621.ENDS.items():
        data,_=cache621.load(tag)
        panel=source(f'{end}-12-31')
        if not release:
            panel=panel[['ticker','date']]
        prior={}
        for yr in range(2015,end+1):
            names,info,take,v,y=year_slice(panel,yr,release)
            key=dict(branch=tag,year=yr)
            out['coverage'].append(dict(**key,**info))
            periods=[str(b) for b in blocks(end) if b.start_time.year==yr]
            if len(periods)!=(1 if yr==end else 4):
                raise ValueError('vintage')
            xp,t=(np.concatenate([np.stack([data[tag,h,b][k] for h in g.H],2)
                                  for b in periods]) for k in ['XP','T'])
            if len(xp)!=len(take):
                raise ValueError('origins')
            if not release:
                continue
            z=prev.features(xp,t)[take,:,:,2]
            c=np.rint(xp[take,:,2]*1.e12)<np.rint(xp[take,:,0]*1.e12)
            r=y/xp[take]
            for j,h in enumerate(g.H):
                obj=g.cohort(r[:,:,j],z[:,:,j],c,v[:,:,j])
                def emit(file,fields,**extra):
                    for i,name in enumerate(names):
                        out[file].append(dict(**key,h=h,ticker=name,**extra,
                            **{p:a[i] for p,a in fields.items()}))
                emit('profiles',obj[0],n=len(r))
                if h in prior:
                    changes,summary=g.change(prior[h],obj)
                    emit('changes',changes)
                    out['summary'].append(dict(**key,h=h,**summary))
                prior[h]=obj
    frames={}
    for k,n in zip(out,(6,306,204,12)):
        if not release and k!='coverage':
            continue
        a=pd.DataFrame(out[k])
        if len(a)!=n:
            raise ValueError(k)
        if k in ('coverage','profiles'):
            first=a[a.year==2015].drop(columns='branch')
            pd.testing.assert_frame_equal(first.iloc[:n//6].reset_index(drop=True),
                                          first.iloc[n//6:].reset_index(drop=True),check_exact=True)
        frames[k]=a
    return frames


def run(check,release):
    guard(696,check,696)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue696.py'],check=True)
    DIR.mkdir(exist_ok=True)
    for k,a in build(release).items():
        packet=a.to_csv(index=False).encode()
        path=DIR/(k+'.csv')
        if check or release and k=='coverage':
            np.testing.assert_equal(path.read_bytes(),packet)
        else:
            with path.open('xb') as f:
                f.write(packet)
        print(k,len(a))
        if k in ('coverage','summary'):
            print(a.to_string(index=False))


if __name__=='__main__':
    run('--check' in sys.argv,'--release' in sys.argv)
