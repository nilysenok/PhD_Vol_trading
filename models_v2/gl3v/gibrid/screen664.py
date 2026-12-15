"""K667. Rebuild historical prefixes twice. No access to evaluation series."""
import subprocess
import sys
import pandas as pd
import numpy as np
from . import queue664 as g
from .screen591 import ROOT,guard,source

DIR=ROOT/'early_664'


def scan(frame,yr,tag):
    names=sorted(frame.ticker.unique())
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    states=g.indicators(frame,axis,names)
    periods=list(pd.period_range('2015Q1',f'{yr-1}Q4',freq='Q'))+[pd.Period(str(yr),freq='Y')]
    joined={}
    for b in periods:
        cut=b.start_time
        pos=axis.searchsorted(np.datetime64(cut,'D'))
        clipped=frame.loc[frame.date<cut].copy()
        local=np.unique(clipped.date.to_numpy('datetime64[D]'))
        x=g.indicators(clipped,local,names)
        np.testing.assert_array_equal(local,axis[:pos])
        np.testing.assert_array_equal(x,states[:pos])
        e,j=g.observe(local,x,names)
        if (e,j)!=g.observe(axis[:pos],states[:pos],names):
            raise ValueError('prefix')
        for k,rows in g.summarize(local,names,e,j).items():
            joined.setdefault(k,[]).extend(dict(branch=tag,block=str(b),**row) for row in rows)
    return joined


def run(check):
    guard(663,check,664)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue664.py'],check=True)
    records=[scan(source(f'{yr}-12-31').loc[lambda a:a.date.dt.year<yr],
                  yr,tag) for yr,tag in [(2016,'full'),(2018,'T2019')]]
    result={k:pd.DataFrame(records[0][k]+records[1][k]) for k in records[0]}
    b=result['bounds']
    tmp=b[b.ticker!='ALL'].groupby(['branch','block','h'])[['wait_ok','live_ok']].sum()
    report=b[b.ticker=='ALL'].merge(tmp.add_suffix('_names').reset_index(),on=['branch','block','h'],validate='1:1')
    report['outer']=report.block.isin(['2016','2018'])
    summary=report.groupby(['branch','h','outer'])[['wait_ok','live_ok']].sum().reset_index()
    result.update(support=report,summary=summary)
    print(summary.to_string(index=False))
    DIR.mkdir(exist_ok=True)
    for k,v in result.items():
        dest=DIR/(k+'.csv')
        data=v.to_csv(index=False).encode()
        if check:
            if dest.read_bytes()!=data:
                raise ValueError(k)
        else:
            with dest.open('xb') as f:
                f.write(data)


if __name__=='__main__':
    run('--check' in sys.argv)
