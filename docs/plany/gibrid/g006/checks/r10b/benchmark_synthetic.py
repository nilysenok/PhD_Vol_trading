"""Performance/aggregation exercise with generated arrays ONLY; never reads empirical inputs."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from fractions import Fraction
import numpy as np
from intervals import qlike_bounds,constants
from aggregate import reduce_cells,parents,partition_risk,bit_bounds,row_counts


def run(rows,actions,block,work=128,q=96):
    assert rows>=17 and actions>0 and block>0
    seed=564563;names=17;rng=np.random.default_rng(seed)
    y=np.exp(rng.normal(0,.35,(rows,1)))
    tick=np.arange(rows)%names;quarter=(np.arange(rows)//names)%4
    mask=(np.arange(rows)//(4*names))%2;z=(np.arange(rows)//(8*names))%2
    H=4*tick+quarter;M=2*H+mask;cell=2*M+z
    nh=names*4;nm=nh*2;nc=nm*2;counts=row_counts(tick,names)
    lower=np.zeros((nc,actions),dtype=object);upper=lower.copy();cnt=None
    integer_width=0;t0=perf_counter();loss_seconds=0.;group_seconds=0.
    for first in range(0,actions,block):
        last=min(actions,first+block)
        f=np.exp(rng.normal(0,.8,(rows,last-first)))
        t=perf_counter();lo,hi=qlike_bounds(y,f,work=work,q=q);loss_seconds+=perf_counter()-t
        integer_width=max(integer_width,int(max((hi-lo).reshape(-1))))
        t=perf_counter();a,b,c=reduce_cells(lo,hi,cell,nc);group_seconds+=perf_counter()-t
        lower[:,first:last]=a;upper[:,first:last]=b
        if cnt is None:cnt=c
        else:np.testing.assert_array_equal(cnt,c)
        print(json.dumps(dict(synthetic_only=True,columns=last,cells=rows*last,elapsed=perf_counter()-t0)),flush=True)
    t=perf_counter();ml,mh=parents(lower,upper,np.arange(nc)//2,nm);hl,hh=parents(ml,mh,np.arange(nm)//2,nh)
    CZ,_=partition_risk(lower,upper,np.repeat(np.arange(names),16),counts,q=q,names=names,cell_counts=cnt)
    CM,_=partition_risk(ml,mh,np.repeat(np.arange(names),8),counts,q=q,names=names,cell_counts=cnt[::2]+cnt[1::2])
    CH,_=partition_risk(hl,hh,np.repeat(np.arange(names),4),counts,q=q,names=names,cell_counts=cnt.reshape(-1,4).sum(axis=1))
    V,U,status,raw=bit_bounds(lower,upper,cnt[::2],cnt[1::2],np.repeat(np.arange(names),8),counts,q=q,names=names)
    V.intersect(CM.subtract(CZ))
    assert CH.upper>=CM.lower and CM.upper>=CZ.lower
    assert V.lower>=0 and V.lower<=U.upper
    aggregate_seconds=perf_counter()-t
    result=dict(synthetic_only=True,seed=seed,rows=rows,actions=actions,cells=rows*actions,block=block,work_bits=work,q_bits=q,terms=constants(work)[1],loss_seconds=loss_seconds,group_seconds=group_seconds,aggregate_seconds=aggregate_seconds,total_seconds=perf_counter()-t0,cells_per_second=rows*actions/loss_seconds,max_width_integer_quanta=integer_width,bit_upper_relation=status,CM_CZ_intersection=True,context_counts=dict(H=nh,M=nm,Z=nc),numpy=np.__version__)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rows',type=int,default=256);p.add_argument('--actions',type=int,default=256);p.add_argument('--block',type=int,default=16);p.add_argument('--work',type=int,default=128);p.add_argument('--q',type=int,default=96);p.add_argument('--label',default='SMALL');a=p.parse_args()
    if not a.label.replace('_','').isalnum():raise ValueError('Output label only')
    result=run(a.rows,a.actions,a.block,a.work,a.q)
    path=Path(__file__).parent/f'SYNTHETIC_{a.label}.json';path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
