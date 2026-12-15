"""K710. Verify S01/S02 coverage before historical shape measurements."""
import sys
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen686 import blocks
from . import queue687 as prev, queue707 as g, queue636 as inputs, queue704

DIR=ROOT/'early_707'
MODES={'S':3,'L':7}


def branch(tag,yr,panel,axis,slots):
    names=sorted(panel.ticker.unique())
    days=axis[axis>=np.datetime64('2015-01-01')]
    cols=[m+'_'+k for m in MODES for k in ('len','price','B','ok')]
    cuts=[(b,np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')) for b in blocks(yr)]
    annual=[]
    support=[]
    all_flags=[]
    for i,name in enumerate(names):
        df=panel[panel.ticker==name]
        d=df.date.to_numpy('datetime64[D]')
        rv=df.rv.to_numpy(float)
        x=slots[axis.searchsorted(d),i]
        c=g.masks(d,x,rv,name,days)
        all_flags.append(c)
        for year in range(2015,yr+1):
            y=np.datetime64(str(year))
            rows=c[days.astype('datetime64[Y]')==y]
            summary=g.coverage(x[d.astype('datetime64[Y]')==y])
            annual.append(dict(branch=tag,year=year,ticker=name,requests=len(rows),
                **dict(zip(cols,rows.sum(0))),sha256=sha256(rows.tobytes()).hexdigest(),**summary))
        for _,start,end in cuts:
            ix=np.flatnonzero((days>=start)&(days<=end))
            for j in [ix[0],ix[-1]]:
                use=d<days[j]
                q=g.masks(d[use],x[use],rv[use],name,days[j:j+1])
                np.testing.assert_array_equal(q[0],c[j])
    grid=np.stack(all_flags,axis=1).astype(bool)
    for block,start,end in cuts:
        history=days<start
        ask=(days>=start)&(days<=end)
        v,_=prev.calendar(panel.loc[panel.date<pd.Timestamp(start),['date','ticker']],names,
                          days[history],start,False)
        for j,h in enumerate(prev.H):
            for mode,col in MODES.items():
                usable=grid[ask,:,col].sum(0)
                dates=v[:,:,j]
                eligible=grid[history,:,col]&~np.isnat(dates)
                pooled=len(np.unique(dates[eligible]))
                for i,name in enumerate(names):
                    own=dates[eligible[:,i],i]
                    active=pooled>=22 and len(own)>0 and usable[i]>0
                    support.append(dict(branch=tag,block=str(block),h=h,ticker=name,mode=mode,
                        pairs=len(own),dates=len(np.unique(own)),pooled=pooled,usable=usable[i],
                        active=int(active)))
    return annual,support


def run(check):
    guard(705,check,707)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue707.py'],check=True)
    records,stats=[],[]
    for tag,yr in [('full',2016),('T2019',2018)]:
        a,b=branch(tag,yr,*inputs.panel_data(f'{yr}-12-31'))
        records.extend(a)
        stats.extend(b)
    annual,support=pd.DataFrame(records),pd.DataFrame(stats)
    result=pd.DataFrame([dict(branch=r['branch'],h=r['h'],mode=m,
                              **{k:r[k] for k in ['n','wins','outer','passed']})
                         for m in MODES for r in queue704.decisions(support[support['mode']==m])])
    if (len(annual),len(support),len(result))!=(102,1836,12):
        raise ValueError('coverage')
    DIR.mkdir(exist_ok=True)
    for name,rows in [('annual',annual),('support',support),('gate',result)]:
        payload=rows.to_csv(index=False).encode()
        dst=DIR/(name+'.csv')
        if check:
            if dst.read_bytes()!=payload:
                raise ValueError(name)
        else:
            with dst.open('xb') as f:
                f.write(payload)
        print(name,len(payload),sha256(payload).hexdigest())
    print(result.to_string(index=False))
    print('WAIT' if result[result['mode']=='L'].passed.all() else 'STOP')


if __name__=='__main__':
    if set(sys.argv[1:])-{'--check'}:
        raise ValueError('support only')
    run('--check' in sys.argv)
