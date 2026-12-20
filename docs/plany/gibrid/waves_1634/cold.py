"""Bounds for a common initial expert allocation on the first encounters."""
import sys
from itertools import combinations
import numpy as np
import pandas as pd
from ..series_844_883 import verify
from . import extend,common,order,bind,screen
from .bank import HERE,OLD,ref


def first(states,required):
    found={}
    for key in sorted(states):
        if 'Q' in key and key in required:
            found.setdefault(states[key],key)
    return list(found.values())


def run(write):
    for name in ('cold.py','COLD.md','bind.csv','bind.py','extend.py','extended_quarter.csv'):
        ref.frozen(HERE/name)
    extend.setup()
    assert (pd.read_csv(HERE/'extended_quarter.csv').status==-1).all()
    required=order.feasibility()[0]
    states=bind.labels('T2019')
    original=first(states,states)
    forced=first(states,required)
    observed=[k for k in original if k in required]
    print('first of all',original,'first required',forced,flush=True)
    packs={k:common.get(k) for k in forced}
    bounds={}
    for size in range(1,len(forced)+1):
        for keys in combinations(forced,size):
            bounds[keys]=extend.incompatible(packs,keys)
    logs=[OLD/'results7/ledger.csv']+[HERE/f'results{i}/ledger.csv' for i in range(1,9)]
    df=pd.concat(pd.read_csv(p) for p in logs)
    ids=[1445,*range(1634,2034)]
    passes={}
    for key,(z,y,a,limits) in packs.items():
        branch,block,_=key.split('_')
        t=df[(df.h==22)&(df.branch==branch)&(df.block==block)].set_index('round').loc[ids]
        metrics=verify.metrics(a[None]*np.exp(z),y)
        np.testing.assert_allclose(metrics,t[['loss','rmse','mae']],rtol=1e-10,atol=1e-12)
        passes[key]=(metrics<limits).all(1)
        np.testing.assert_array_equal(passes[key],t[['q_ok','rmse_ok','mae_ok']].all(axis=1))
    out=[]
    for keys,(status,margin) in bounds.items():
        p=np.stack([passes[k] for k in keys]).all(0)
        assert not p.any() or status!=-1
        out.append(dict(first_all=int(set(keys)==set(observed)),first_required=int(list(keys)==forced),
                        keys=' '.join(keys),states=' '.join(str(states[k]) for k in keys),
                        status=status,margin=margin,vertices=int(p.sum()),base=int(p[0])))
    t=pd.DataFrame(out)
    print(t.to_string(index=False))
    screen.save(HERE/'cold.csv',t,write)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
