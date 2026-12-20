"""Reassignment sensitivity, plus two causal sets of 25 first-morning states."""
import os,sys
from itertools import permutations,combinations
from pathlib import Path
import numpy as np
import pandas as pd
from .bank import HERE,N,restore,ref
from . import order,screen,verify_ordinal


def coverage(signals,keys,groups):
    picks=set()
    for scores in signals:
        idx=sorted(range(8),key=lambda j:scores[keys[j]])
        available=[j for j in range(1,8) if scores[keys[idx[j-1]]]<scores[keys[idx[j]]]]
        for i,j in combinations(available,2):
            subsets=(idx[:i],idx[i:j],idx[j:])
            picks.add(tuple(sorted(sum(1<<p for p in s) for s in subsets)))
    grid=1<<np.array(list(permutations(range(8))),dtype=np.int16)
    table=np.zeros(256,dtype=np.int8)
    for k,status in groups.items():
        table[sum(1<<keys.index(j) for j in k)]=status
    lookup=np.zeros((256,len(grid)),dtype=np.int8)
    for m in range(1,256):
        lookup[m]=table[grid[:,[(m>>j)&1==1 for j in range(8)]].sum(1)]
    best=np.full(len(grid),-1,dtype=np.int8)
    for a,b,c in picks:
        best=np.maximum(best,np.minimum(lookup[a],np.minimum(lookup[b],lookup[c])))
    out=(int((best>=0).sum()),int((best==1).sum()))
    assert out==tuple(verify_ordinal.coverage(signals)) and best[0]==1
    return dict(possible=out[0],proven=out[1],all=len(grid),partitions=len(picks))


def assign(db,keys,groups):
    # All historical forecasts of this branch only. No target, outcome or outcome mask.
    earlier=[]
    out=[]
    records={}
    for key in sorted(k for k in db if k.startswith('T2019_') and 'Q' in k and k.endswith('_22')):
        x=db[key]
        dates=x['s']
        u=np.log(x['V']/x['J'])
        alt=np.log(x['V'])-np.log(x['J2'])
        current=np.round(np.median(u,axis=2),8)
        np.testing.assert_array_equal(current,np.round(np.sort(alt,axis=2)[:,:,8],8))
        if key in keys:
            assert len(earlier) and earlier[-1][0]<dates[0]
            vals=np.stack([q[1] for q in earlier])
            for method in ('all','recent22'):
                hist=vals if method=='all' else vals[-22:]
                assert len(hist)>=22
                # Mid-rank thirds. Boundary ties belong to the lower class.
                q=(hist<current[:,0]).sum(0)*2+(hist==current[:,0]).sum(0)
                c=(3*q>2*len(hist)).astype(int)+(3*q>4*len(hist))
                for i,name in enumerate(N):
                    col=sorted(hist[:,i].tolist())
                    import bisect
                    check=bisect.bisect_left(col,current[i,0])+bisect.bisect_right(col,current[i,0])
                    assert c[i]==int(3*check>2*len(hist))+int(3*check>4*len(hist))
                    records.setdefault((name,method),{})[key]=c[i]
        earlier.extend(zip(dates,current.T))
    for (name,method),v in records.items():
        assert sorted(v)==keys
        children=[tuple(k for k in keys if v[k]==g) for g in set(v.values())]
        out.append(dict(source=name,method=method,states=len(children),
                        status=min(groups[k] for k in children)))
    return pd.DataFrame(out)


def run(write):
    for name in ('ORDINAL.md','ordinal.py','verify_ordinal.py','refined.csv','refined_order.csv'):
        ref.frozen(HERE/name)
    keys,groups=order.feasibility()
    for row in pd.read_csv(HERE/'refined.csv').itertuples():
        groups[tuple(row.quarters.split())]=row.status
    db=restore(Path(os.environ['GIBRID_CACHE']))
    series={k:order.columns(db[k],False) for k in keys}
    signals=[{k:series[k][s] for k in keys} for s in series[keys[0]]]
    result=coverage(signals,keys,groups)
    print(result)
    screen.save(HERE/'permutation.csv',pd.DataFrame([result]),write)
    t=assign(db,keys,groups)
    assert len(t)==50
    print(t.groupby(['method','status']).size())
    print(t[t.status>=0])
    screen.save(HERE/'ordinal.csv',t,write)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
