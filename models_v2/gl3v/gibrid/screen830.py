"""K833 support-only preflight. Does not calculate any forecast loss."""
from pathlib import Path
from hashlib import sha256
import subprocess
import numpy as np
import pandas as pd
from .screen591 import ROOT,source
from . import queue830 as r

OUT=ROOT/'early_830'


def preflight():
    repo=ROOT.parents[2]
    assert repo.name=='PhD_Vol_trading_gl3v_gibrid'
    assert subprocess.check_output(['git','branch','--show-current'],cwd=repo).strip()==b'gl3-v-gibrid'
    card=ROOT/'kartochki/K833_krug830.md'
    assert subprocess.check_output(['git','show','HEAD:'+str(card.relative_to(repo))],cwd=repo).strip()==card.read_bytes().strip()
    assert not list(OUT.glob('*'))


def main():
    preflight()
    OUT.mkdir(exist_ok=True)
    support=[];ready=[]
    for tag,yr in [('full',2016),('T2019',2018)]:
        frame=source(f'{yr}-12-31');names=sorted(frame.ticker.unique())
        s=np.unique(frame.date.to_numpy('datetime64[D]'))
        s=s[s>=np.datetime64('2014-08-01')]
        data=r.records(frame,s,names)
        state,rows=r.sequential(data,yr)
        rows['branch']=tag;support.append(rows)
        blocks=np.array([str(yr) if pd.Timestamp(d).year==yr else str(pd.Period(d,freq='Q')) for d in s])
        # Physical prefix recreation at both ends of each frozen issue block.
        blocks=np.array([str(yr) if pd.Timestamp(d).year==yr else str(pd.Period(d,freq='Q')) for d in s])
        for block in pd.unique(blocks):
            at=np.flatnonzero(blocks==block)
            for k in (at[0],at[-1]):
                prefix=frame[frame.date<pd.Timestamp(s[k])]
                z,ok,b=r.basis(prefix,s[[k]],names)
                for field,value in [('z',z),('ok',ok),('b',b)]:
                    np.testing.assert_array_equal(value,data[field][[k]])
        path=OUT/f'prefix_{tag}.npz'
        with path.open('xb') as f:np.savez_compressed(f,names=names,**data,**state)
        print(path.name,sha256(path.read_bytes()).hexdigest(),flush=True)
    pd.concat(support,ignore_index=True).to_csv(OUT/'support.csv',index=False)
    import sys
    subprocess.run([sys.executable,str(ROOT/'deep_830/support_gate.py')],check=True)


if __name__=='__main__':main()
