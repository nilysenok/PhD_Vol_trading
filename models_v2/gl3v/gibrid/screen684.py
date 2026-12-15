"""K687. Development inputs only. No evaluation of forecasts."""
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from . import queue684 as g
from .screen591 import ROOT,guard,source
from .screen683 import blocks

DIR=ROOT/'early_684'


def build(year,tag,frame):
    studies=[]
    records=[]
    axis,names,q,has=g.prior.matrix(frame)
    if axis[-1]>np.datetime64(str(year)+'-12-31'):
        raise ValueError('end')
    for block in blocks(year):
        cut=np.datetime64(block.start_time,'D')
        end=axis.searchsorted(cut)
        short=frame[frame.date<pd.Timestamp(cut)].copy()
        d2,n2,q2,has2=g.prior.matrix(short)
        np.testing.assert_array_equal(d2,axis[:end])
        if n2!=names:
            raise ValueError('universe')
        for h in (1,5,22):
            key=dict(branch=tag,block=str(block),h=h)
            study=g.design(q2,has2,h)
            other=g.design(q[:end],has[:end],h)
            for x,y in zip(study,other):
                for left,right in zip(x,y):
                    np.testing.assert_equal(left,right)
            x,y=g.pack(study)
            beta=g.setup(x,y,{})[-1]
            for i,(_,_,_,info) in enumerate(study):
                records.append(dict(**key,ticker=names[i],**info,**dict(zip(('Al','Au','Aa'),beta[i,3:]))))
            studies.append((key,names,study))
    return records,studies


def precheck(table,old):
    idx=['branch','block','h','ticker']
    a=table.set_index(idx,verify_integrity=True).sort_index()
    b=old.set_index(idx,verify_integrity=True).sort_index()
    if not a.index.equals(b.index) or len(a)!=918:
        raise ValueError('precheck')
    for k in ('n','high'):
        np.testing.assert_array_equal(a[k],b[k])
    for k in ('M','W','z','Y','Al','Au','Aa'):
        np.testing.assert_allclose(a[k],b[k],rtol=1.e-9,atol=1.e-9)


def save(name,df,check):
    dest=DIR/(name+'.csv')
    payload=df.to_csv(index=False).encode()
    if check:
        if dest.read_bytes()!=payload:
            raise ValueError(name)
    else:
        with dest.open('xb') as f:
            f.write(payload)


def run(check,release):
    guard(684,check,684)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_queue684.py'],check=True)
    records,bank=[],[]
    for tag,year in [('full',2016),('T2019',2018)]:
        graph,studies=build(year,tag,source(f'{year}-12-31'))
        records.extend(graph)
        bank.extend(studies)
    graph=pd.DataFrame(records)
    old=pd.read_csv(ROOT/'early_683/graph.csv',usecols=list(graph.columns),dtype={'block':str})
    precheck(graph,old)
    DIR.mkdir(exist_ok=True)
    save('support',graph,check or release)
    print('precheck',len(graph))
    if not release and not (check and (DIR/'sensitivity.csv').exists()):
        return
    results,audits=[],[]
    for args in bank:
        impact,errors=g.summary(*args)
        results.extend(impact)
        audits.append(errors)
    save('sensitivity',pd.DataFrame(results),check)
    save('diagnostics',pd.DataFrame(audits),check)
    print('rows',len(results))


if __name__=='__main__':
    run('--check' in sys.argv,'--release' in sys.argv)
