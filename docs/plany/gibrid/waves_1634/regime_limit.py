"""Minimum number of different common portfolios over the nine necessary quarters."""
import os,sys
from itertools import combinations
import numpy as np
import pandas as pd
from . import hull,common,screen
from .bank import HERE,ref


def run(write):
    for name in ('common.csv','common.py','regime_limit.py','REGIME.md'):
        ref.frozen(HERE/name)
    hull.init(os.environ['GIBRID_CACHE'])
    q=pd.read_csv(HERE/'scale.csv')
    keys=q.loc[(q.status==1)&q.block.str.startswith('T2019'),'block'].tolist()
    packs={key:common.get(key) for key in keys}
    cold='T2019_2015Q1_22'
    assert np.max(abs(packs[cold][0]))<1e-12
    keys.remove(cold)
    assert len(keys)==8
    groups={}
    t=pd.read_csv(HERE/'common.csv')
    for key in keys:
        groups[(key,)]=1
    for row in t.itertuples():
        if row.left in keys and row.right in keys:
            groups[tuple(sorted([row.left,row.right]))]=row.status
    assert len(groups)==36
    report=[]
    for size in range(3,9):
        for group in combinations(keys,size):
            if any(groups[sub]==-1 for sub in combinations(group,size-1)):
                groups[group]=-1
                continue
            res=common.test(packs,group)
            groups[group]=res['status']
            report.append(dict(quarters=' '.join(group),**res))
    assert len(groups)==255
    # Dynamic programming over subsets for optimistic and witnessed counts.
    results=[]
    for min_status in (0,1):
        need={():0}
        for size in range(1,9):
            for subset in combinations(keys,size):
                need[subset]=1+min(need[tuple(x for x in subset if x not in g)]
                                   for g,v in groups.items() if v>=min_status and set(g)<=set(subset))
        target=need[tuple(keys)]
        # Separate recursion enumerates unlabeled partitions.
        def feasible(rest,budget):
            if not rest:
                return True
            if budget<=0:
                return False
            for n in range(len(rest)-1,-1,-1):
                for sub in combinations(rest[1:],n):
                    if groups[(rest[0],*sub)]>=min_status and feasible(
                            tuple(k for k in rest[1:] if k not in sub),budget-1):
                        return True
            return False
        assert feasible(tuple(keys),target) and not feasible(tuple(keys),target-1)
        results.append(target)
    print('NUMBER OF STATES',results,'counts',pd.Series(groups.values()).value_counts().to_dict())
    screen.save(HERE/'regime_groups.csv',pd.DataFrame(report),write)
    screen.save(HERE/'regime_limit.csv',pd.DataFrame([dict(lower=results[0],upper=results[1],
                                        tested=len(report),unknown=sum(v==0 for v in groups.values()))]),write)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
