"""K724. Development archive only. No labels."""
import sys
from hashlib import sha256
import subprocess
import gzip
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from . import cache621,queue721 as g

DIR=ROOT/'early_721'


def branch(tag,yr,panel,archive):
    names=sorted(panel.ticker.unique())
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    days=axis[axis>=np.datetime64('2015-01-01')]
    dates=[]
    prices=[]
    for b in blocks(yr):
        s=days[(days>=np.datetime64(b.start_time,'D'))&(days<=np.datetime64(b.end_time,'D'))]
        f=np.stack([archive[tag,h,str(b)]['XP'] for h in (1,5,22)],axis=2)
        if f.shape!=(len(s),17,3):
            raise ValueError('misaligned')
        prices.append(f)
        dates.append(s)
    np.testing.assert_array_equal(np.concatenate(dates),days)
    f=np.concatenate(prices)
    values=g.centers(panel,names,days)
    flags,data=g.shape(f,values)
    rows,summary,stats=[],[],[]
    for b,s in zip(blocks(yr),dates):
        ix=days.searchsorted(s)
        for t in (ix[0],ix[-1]):
            short=panel[panel.date<pd.Timestamp(days[t])]
            first=max(0,t-1)
            inputs=g.centers(short,names,days[first:t+1])
            np.testing.assert_array_equal(inputs,values[first:t+1])
            for new,old in zip(g.shape(f[first:t+1].copy(),inputs),(flags,data)):
                np.testing.assert_allclose(new[-1],old[t],rtol=1.e-12,atol=1.e-12)
        key=dict(branch=tag,block=str(b))
        summary.extend(g.summary(key,names,f[ix],flags[ix],data[ix]))
        stats.extend(g.checks(key,data,ix,days<s[0]))
        frame=pd.DataFrame(dict(**key,date=np.repeat(s,17),ticker=np.tile(names,len(s))))
        frame[g.FLAGS]=flags[ix].reshape(-1,len(g.FLAGS))
        frame[g.FIELDS]=data[ix].reshape(-1,len(g.FIELDS))
        rows.append(frame)
    return pd.concat(rows,ignore_index=True),summary,stats


def run(check):
    guard(720,check,721)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue721.py'],check=True)
    parent=ROOT/'early_720'
    for k,s in [('stats.csv','0c8c678d4e53765b0d228f27fc64a136df228d0f14446d10ed802d65ebe3cadf'),
                ('summary.csv','7e20e75ffd0caa9c1a3953e28a7955482d89130b48f02d11f4c5d799abb231b6'),
                ('gate.csv','660bf2af6a68ce53a6fa864ab5efa79cb44c50bd92c5c02210fcab44c3e97ba1'),
                ('panel.csv.gz','f89d254d83ffe9aa9db7ad0a6f2882a20c1934a433688fc9a3c4afe79fec41c4')]:
        if sha256((parent/k).read_bytes()).hexdigest()!=s:
            raise ValueError(k)
    records,summary,stats=[],[],[]
    for tag,yr in cache621.ENDS.items():
        data,_=cache621.load(tag)
        a,b,c=branch(tag,yr,source(f'{yr}-12-31'),data)
        records.append(a)
        summary.extend(b)
        stats.extend(c)
    panel=pd.concat(records,ignore_index=True)
    ref=pd.read_csv(parent/'panel.csv.gz',dtype={'block':str},float_precision='round_trip')
    pd.testing.assert_frame_equal(panel[['branch','block','date','ticker']].assign(date=panel.date.dt.strftime('%Y-%m-%d')),
                                  ref[['branch','block','date','ticker']])
    np.testing.assert_array_equal(panel.peer,ref.peer)
    np.testing.assert_allclose(panel.III,ref.III,rtol=0.,atol=1.e-11)
    stats=pd.DataFrame(stats)
    decisions=[]
    for (tag,k),a in stats.groupby(['branch','signal']):
        inside=a.block.str.contains('Q')
        n=inside.sum()
        wins=a.active[inside].sum()
        outer=a.active[~inside].item()
        decisions.append(dict(branch=tag,signal=k,n=n,wins=wins,outer=outer,
                              passed=int(outer and wins*4>=n*3)))
    if (len(summary),len(stats),len(decisions))!=(306,54,6):
        raise ValueError('coverage')
    DIR.mkdir(exist_ok=True)
    for name,obj in [('stats',stats),('summary',summary),('gate',decisions),('panel',panel)]:
        payload=pd.DataFrame(obj).to_csv(index=False).encode()
        dst=DIR/(name+('.csv.gz' if name=='panel' else '.csv'))
        if name=='panel':
            payload=gzip.compress(payload,mtime=0)
        if check:
            if dst.read_bytes()!=payload:
                raise ValueError(name)
        else:
            with dst.open('xb') as f:
                f.write(payload)
        print(name,len(payload),sha256(payload).hexdigest())
    print(pd.DataFrame(decisions))


if __name__=='__main__':
    if set(sys.argv[1:])-{'--check'}:
        raise ValueError('diagnostics only')
    run('--check' in sys.argv)
