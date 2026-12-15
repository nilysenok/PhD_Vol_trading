"""K711. Identification checks before any RV forecast or scoring."""
import sys
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen686 import blocks
from . import queue687 as prev, queue708 as g, queue636 as inputs, queue704

DIR=ROOT/'early_708'


def branch(tag,yr,panel,axis,slots):
    names=sorted(panel.ticker.unique())
    days=axis[axis>=np.datetime64('2015-01-01')]
    cuts=[(b,np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')) for b in blocks(yr)]
    annual,support,contrast=[],[],[]
    all_flags,all_values=[],[]
    for i,name in enumerate(names):
        d=panel.loc[panel.ticker==name,'date'].to_numpy('datetime64[D]')
        x=slots[axis.searchsorted(d),i]
        c,y=g.features(d,x,days)
        all_flags.append(c[:,-1])
        all_values.append(y)
        for year in range(2015,yr+1):
            ix=days.astype('datetime64[Y]')==np.datetime64(str(year))
            rows=c[ix]
            info={}
            for key,vec in zip(g.KEYS,y[ix].T):
                info[key+'_sum']=vec.sum()
                info[key+'_sq']=(vec**2).sum()
                info[key+'_nz']=(abs(vec)>1e-12).sum()
            annual.append(dict(branch=tag,year=year,ticker=name,requests=len(rows),
                **dict(zip(g.STATS,rows.sum(0))),sha256=sha256(rows.tobytes()).hexdigest(),**info))
        for _,start,end in cuts:
            ix=np.flatnonzero((days>=start)&(days<=end))
            for j in [ix[0],ix[-1]]:
                use=d<days[j]
                q,r=g.features(d[use][-23:],x[use][-23:],days[j:j+1])
                np.testing.assert_array_equal(q[0],c[j])
                np.testing.assert_allclose(r[0],y[j],rtol=0,atol=1e-13)
    grid=np.stack(all_flags,axis=1).astype(bool)
    data=np.stack(all_values,axis=1)
    for block,start,end in cuts:
        history=days<start
        ask=(days>=start)&(days<=end)
        v,_=prev.calendar(panel.loc[panel.date<pd.Timestamp(start),['date','ticker']],names,
                          days[history],start,False)
        for j,h in enumerate(prev.H):
            usable=grid[ask].sum(0)
            dates=v[:,:,j]
            eligible=grid[history]&~np.isnat(dates)
            pooled=len(np.unique(dates[eligible]))
            key=dict(branch=tag,block=str(block),h=h)
            ready=pooled>=22 and eligible.any(0).all() and (usable>0).all()
            tests=list(g.compare(data[history],eligible)) if ready else []
            contrast.extend(dict(**key,**t) for t in tests)
            flags={ch:int(ready and all(t['passed'] for t in tests if t['channel']==ch))
                   for ch in g.TESTS}
            for i,name in enumerate(names):
                own=dates[eligible[:,i],i]
                support.append(dict(**key,ticker=name,pairs=len(own),dates=len(np.unique(own)),
                    pooled=pooled,usable=usable[i],active=int(pooled>=22 and len(own)>0 and usable[i]>0),
                    **flags))
    return annual,support,contrast


def run(check):
    guard(708,check,708)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue708.py'],check=True)
    records,stats,tests=[],[],[]
    for tag,yr in [('full',2016),('T2019',2018)]:
        a,b,c=branch(tag,yr,*inputs.panel_data(f'{yr}-12-31'))
        records.extend(a)
        stats.extend(b)
        tests.extend(c)
    annual,support,contrast=map(pd.DataFrame,(records,stats,tests))
    result=pd.DataFrame([dict(channel=m,**r) for m in ['active',*g.TESTS]
                         for r in queue704.decisions(support.assign(active=support[m]))])
    if (len(annual),len(support),len(result))!=(102,918,24):
        raise ValueError('coverage')
    DIR.mkdir(exist_ok=True)
    for name,rows in [('annual',annual),('support',support),('contrast',contrast),('gate',result)]:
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


if __name__=='__main__':
    if set(sys.argv[1:])-{'--check'}:
        raise ValueError('diagnostics only')
    run('--check' in sys.argv)
