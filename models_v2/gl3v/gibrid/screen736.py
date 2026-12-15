"""K739. No forecasting. Compare restrictions on archived early XP responses."""
import sys
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from . import queue736 as g,cache621,pair591
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from .open619 import admissible

DIR=ROOT/'early_736'


def ledger(tag,year,names,menu,points,out):
    frame=source(f'{year}-12-31')
    ins=g.q.initial(frame)
    if list(ins.columns)!=names or g.q.points(list(g.q.pairs(ins)),'main')!=points:
        raise ValueError('geometry')
    data,_=cache621.load(tag)
    table=frame.pivot(index='date',columns='ticker',values='rv').sort_index().loc[:,names]
    axis=table.index.to_numpy('datetime64[D]')
    history={h:[] for h in (1,5,22)}
    for b in blocks(year):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        series=table.iloc[:axis.searchsorted(s[-1])]
        z=g.signal(series,s)
        for t in (0,-1):
            short=g.signal(table.iloc[:axis.searchsorted(s[t])],s[[t]])
            np.testing.assert_array_equal(short,z[[t]])
        out['signals'].extend(dict(branch=tag,s=str(d),Z=int(v) if np.isfinite(v) else None)
                              for d,v in zip(s,z))
        sub=frame[frame.date<=pd.Timestamp(end)]
        for h in history:
            xp=data[tag,h,str(b)]['XP']
            y,v=pair591.labels(sub,s,names,h)
            mask=admissible(names,y,v)
            if ((v[mask]>end)|(v[mask]<=np.broadcast_to(s[:,None],v.shape)[mask])).any():
                raise ValueError('block')
            current=g.sample(z,np.where(mask,y,np.nan),xp,v)
            past=g.pool(history[h],start)
            rows,summary=g.study(names,menu,past,current)
            key=dict(branch=tag,block=str(b),h=h)
            out['slopes'].extend(dict(**key,**row) for row in rows)
            out['summary'].append(dict(**key,**summary))
            if str(b)!=str(year):
                history[h].append(current)


def run(check):
    guard(735,check,736)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue735.py',
                    'tests/gl3v_gibrid/test_queue736.py'],check=True)
    file=ROOT/'early_735/profile.csv'
    if sha256(file.read_bytes()).hexdigest()!='fa6fd0af6a31b68091bc10d6dc8a302ca7761da2abcf69e61ae80b23d9d40b2e':
        raise ValueError('source')
    rows=pd.read_csv(file).query("part=='all' and spec=='main'")
    names=list(rows.ticker)
    points=list(zip(rows.b.tolist(),rows.l.tolist()))
    menu,records=g.menus(points,names)
    out=dict(menus=records,signals=[],slopes=[],summary=[])
    for tag,year in cache621.ENDS.items():
        ledger(tag,year,names,menu,points,out)
    if len(out['slopes'])!=918 or len(out['summary'])!=54:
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
