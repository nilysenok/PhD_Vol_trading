"""K740. No forecasting. Compare restrictions on archived early XP responses."""
import sys
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from . import queue737 as g,cache621,pair591
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from .open619 import admissible

DIR=ROOT/'early_737'


def read(key,sha):
    path=ROOT/'early_736'/(key+'.csv')
    if sha256(path.read_bytes()).hexdigest()!=sha:
        raise ValueError(key)
    return pd.read_csv(path,dtype={'block':str})


def ledger(tag,year,names,points,out,signals,summary):
    frame=source(f'{year}-12-31')
    ins=g.q.initial(frame)
    if list(ins.columns)!=names or g.q.points(list(g.q.pairs(ins)),'main')!=points:
        raise ValueError('geometry')
    beta=[b for b,_ in points]
    data,_=cache621.load(tag)
    table=frame.pivot(index='date',columns='ticker',values='rv').sort_index().loc[:,names]
    axis=table.index.to_numpy('datetime64[D]')
    for b in blocks(year):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        flags=g.flags(table.iloc[:axis.searchsorted(s[-1])],s)
        for t in (0,-1):
            short=g.flags(table.iloc[:axis.searchsorted(s[t])],s[[t]])
            if short[0]!=flags[t]:
                raise ValueError('prefix')
        z=np.array([g.q.event(*v)['excess'] if v else np.nan for v in flags])
        np.testing.assert_array_equal(z,signals.loc[tag].loc[s.astype(str),'Z'].to_numpy())
        sub=frame[frame.date<=pd.Timestamp(end)]
        for h in (1,5,22):
            y,v=pair591.labels(sub,s,names,h)
            mask=admissible(names,y,v)
            if ((v[mask]>end)|(v[mask]<=np.broadcast_to(s[:,None],v.shape)[mask])).any():
                raise ValueError('block')
            _,r,_=g.prev.sample(z,np.where(mask,y,np.nan),data[tag,h,str(b)]['XP'],v)
            ids=np.flatnonzero(np.isfinite(z)&mask.all(1))
            old=summary.loc[tag,str(b),h]
            dates=[set(map(str,v[i])) for i in ids]
            if len(ids)!=old.n or sum(len(d)>1 for d in dates)!=old.shifted:
                raise ValueError('mask')
            obs=[g.make(*flags[i],list(map(int,r[i])),beta) for i in ids]
            p,rows=g.study(obs,dates)
            key=dict(branch=tag,block=str(b),h=h)
            out['decomp'].extend(dict(**key,**row) for row in p)
            out['summary'].extend(dict(**key,**row) for row in rows)


def run(check):
    guard(735,check,737)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue735.py',
                    'tests/gl3v_gibrid/test_queue736.py','tests/gl3v_gibrid/test_queue737.py'],check=True)
    file=ROOT/'early_735/profile.csv'
    if sha256(file.read_bytes()).hexdigest()!='fa6fd0af6a31b68091bc10d6dc8a302ca7761da2abcf69e61ae80b23d9d40b2e':
        raise ValueError('source')
    rows=pd.read_csv(file).query("part=='all' and spec=='main'")
    names=list(rows.ticker)
    points=list(zip(rows.b.tolist(),rows.l.tolist()))
    signals=read('signals','1f8f6e5712fdb24f5831e32cf1618ba9ecf00e6951ee6acbfc51752d95bb4e86').set_index(['branch','s']).sort_index()
    summary=read('summary','77ccecd3f8422f25cb32019755aef1ec6784bbf37029cd3e742c1567e0a5dd50').set_index(['branch','block','h']).sort_index()
    out=dict(decomp=[],summary=[])
    for tag,year in cache621.ENDS.items():
        ledger(tag,year,names,points,out,signals,summary)
    if len(out['decomp'])!=216 or len(out['summary'])!=162:
        raise ValueError('size')
    DIR.mkdir(exist_ok=True)
    for name,records in out.items():
        raw=pd.DataFrame(records).to_csv(index=False).encode()
        path=DIR/(name+'.csv')
        if check:
            if path.read_bytes()!=raw:
                raise ValueError(name)
        else:
            with path.open('xb') as f:
                f.write(raw)
        print(name,len(records),sha256(raw).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
