"""K735. Audit distribution and directional stability on early sessions."""
import sys
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from . import queue732 as g,cache621
from .screen591 import ROOT,guard
from .screen686 import blocks

DIR=ROOT/'early_732'


def panel_stats(tag,yr,out):
    frame,names,axis,c=g.inputs(f'{yr}-12-31')
    days=axis[axis>=np.datetime64('2015-01-01')]
    idx=g.calendar(frame,names,axis,days)
    values=g.snapshot(c,idx)
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        mask=(days>=start)&(days<=end)
        for ix in np.flatnonzero(mask)[[0,-1]]:
            prefix=frame[frame.date<pd.Timestamp(days[ix])]
            stop=axis.searchsorted(days[ix])
            got=g.calendar(prefix,names,axis[:stop],days[[ix]])
            np.testing.assert_array_equal(got,idx[[ix]])
            for original,new in zip(values,g.snapshot(c[:stop],got)):
                np.testing.assert_array_equal(original[[ix]],new)
        stats,donors,all0,four=[x[mask] for x in values]
        base=dict(branch=tag,block=str(b))
        out['masks'].append(dict(**base,sha256=sha256(donors.astype('<u4').tobytes()).hexdigest()))
        for j,name in enumerate(names):
            key=dict(**base,ticker=name)
            d=idx[mask,j]
            _,unique=np.unique(d,return_index=True)
            data=stats[:,j]
            ready=data[:,2]>0
            common=data[:,5]>0
            n=len(np.unique(d[ready]))
            out['coverage'].append(dict(**key,requests=len(d),ready=ready.sum(),dates=n,
                **dict(zip(['six','twelve','market','zeroQ','zeroE'],data.sum(0)[:5]))))
            for k,bit in enumerate(donors[unique,j].T):
                code,q=np.unique(bit[bit>0],return_counts=True)
                m=[bin(x).count('1') for x in code]
                out['slots'].append(dict(**key,k=k,count=q.sum(),minimum=min(m) if m else None,
                    maximum=max(m) if m else None,sets=len(q),single=(q==1).sum()))
            use=dict(all=ready,common=common,four=common)
            if str(b)==str(yr):
                use['unique']=ready&np.isin(np.arange(len(d)),unique)
            for part,select in use.items():
                scores=(four if part=='four' else all0)[select,j]
                row=dict(**key,part=part,ready=len(scores),dates=len(np.unique(d[select])))
                if len(scores):
                    row.update(zip(g.FIELDS,scores.mean(0)))
                out['summary'].append(row)


def gate(table):
    for (branch,part),rows in table[table.part!='unique'].groupby(['branch','part']):
        for k,sign in [('N',1),('R',1),('Z+',1),('Z-',-1)]:
            flags={}
            for block,data in rows.groupby('block'):
                x=data[k[0]]*sign
                flags[block]=bool(data.dates.min()>=2 and len(data)==17 and
                                  (x>1.e-12).sum()>=9 and x.mean()>1.e-12)
            q=[f for b,f in flags.items() if 'Q' in b]
            outer=flags[str(cache621.ENDS[branch])]
            yield dict(branch=branch,part=part,signal=k,n=len(q),wins=sum(q),outer=int(outer),
                passed=int(outer and sum(q)*4>=3*len(q)))


def run(check):
    guard(732,check,732)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue732.py'],check=True)
    out={k:[] for k in ['coverage','slots','masks','summary']}
    for tag,yr in cache621.ENDS.items():
        panel_stats(tag,yr,out)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    result['gate']=pd.DataFrame(gate(result['summary']))
    if list(map(len,result.values()))!=[306,12240,18,952,24]:
        raise ArithmeticError('rows')
    print(result['gate'])
    DIR.mkdir(exist_ok=True)
    for k,data in result.items():
        path=DIR/(k+'.csv')
        raw=data.to_csv(index=False).encode()
        if check:
            if path.read_bytes()!=raw:
                raise ValueError('replay '+k)
        else:
            with path.open('xb') as f:
                f.write(raw)
        print(k,len(data),sha256(raw).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
