"""K729. Development only, no fitting and no new loss calculations."""
import sys
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from . import pair591 as p, cache621, queue726 as g

DIR=ROOT/'early_726'


def run(check):
    guard(726,check,726)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue726.py'],check=True)
    laws=list(g.theory())
    rows,groups,calendar=[],[],[]
    for tag,yr in cache621.ENDS.items():
        data,ledger=cache621.load(tag)
        panel=source(f'{yr}-12-31')
        days=np.unique(panel.date.to_numpy('datetime64[D]'))
        names=sorted(panel.ticker.unique())
        for b in blocks(yr):
            end=np.datetime64(b.end_time,'D')
            s=days[(days>=np.datetime64(b.start_time,'D'))&(days<=end)]
            sub=panel[panel.date<=pd.Timestamp(end)]
            t=p.query(sub,s,names)['t']
            for ix in [0,-1]:
                past=sub[sub.date<pd.Timestamp(s[ix])]
                np.testing.assert_array_equal(t[ix],p.query(past,s[[ix]],names)['t'][0])
            for h in (1,5,22):
                key=dict(branch=tag,block=str(b),h=h)
                y,v=p.labels(sub,s,names,h)
                full,dates=p.labels(panel,s,names,h)
                np.testing.assert_array_equal(y,np.where(dates<=end,full,np.nan))
                np.testing.assert_array_equal(v,np.where(dates<=end,dates,np.datetime64('NaT','D')))
                ref=ledger[(ledger.rule=='XP')&(ledger.h==h)&(ledger.block==str(b))]
                if (y>0).sum()!=ref.n.item() or (y==0).sum()!=ref.zeros.item():
                    raise ValueError('support')
                r=y/data[tag,h,str(b)]['XP']
                for ix,name in enumerate(names):
                    use=y[:,ix]>0
                    a,c=s[use],v[use,ix]
                    calendar.append(dict(**key,ticker=name,first_s=str(a[0]),last_s=str(a[-1]),
                                         first_v=str(c[0]),last_v=str(c[-1])))
                rows.extend(dict(**key,**item) for item in g.parts(r,v,names))
                if str(b)==str(yr):
                    groups.extend(dict(**key,**item) for item in g.groups(r,names,s,t))
    summary=pd.DataFrame(rows)
    gate=list(g.gates(summary,laws))
    if len(gate)!=75 or len(summary)!=972:
        raise ValueError('size')
    result=dict(calendar=pd.DataFrame(calendar),summary=summary,groups=pd.DataFrame(groups),theory=pd.DataFrame(laws),gate=pd.DataFrame(gate))
    DIR.mkdir(exist_ok=True)
    for name,table in result.items():
        payload=table.to_csv(index=False).encode()
        target=DIR/(name+'.csv')
        if check:
            if target.read_bytes()!=payload:
                raise ValueError(name)
        else:
            with target.open('xb') as f0:
                f0.write(payload)
        print(name,len(table),sha256(payload).hexdigest())
    print(result['gate'].query('passed==1').to_string(index=False))


if __name__=='__main__':
    run('--check' in sys.argv)
