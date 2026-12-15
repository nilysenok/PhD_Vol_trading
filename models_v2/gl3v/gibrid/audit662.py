"""A662-A. Profile opening changes without forecasts or labels."""
from pathlib import Path
import numpy as np
import pandas as pd
from .screen591 import ROOT

OUT=ROOT/'g006/parts/a662'
REL=['branch','block']
FIELDS=['g','a','r','z','w']


def counts(a,b):
    if not a.index.equals(b.index) or not a.index.is_unique:
        raise ValueError('keys')
    on=a.ready.eq(1)
    if (b.ready>on).any() or not (np.sign(a.g[on])*np.sign(a.a[on])==a.W4[on]).all():
        raise ValueError('coverage or sign')
    rows=b[['ready']].astype(int).copy()
    rows['second']=np.where(b.start<0,-1,b.start.astype('int64')%86400)
    rows['total']=1
    rows['active']=on.astype(int)
    for k in FIELDS:
        rows[k]=(on&a[k].ne(0)).astype(int)
    tables={}
    for col in ('block','ticker','second'):
        key=REL+['ready']+([] if col=='block' else [col])
        tables[col]=rows.reset_index().groupby(key)[['total','active']+FIELDS].sum().reset_index()
    return tables


def run():
    dirs=[ROOT/f'early_{n}' for n in (661,662)]
    def read(base,file):
        return pd.read_csv(base/(file+'.csv'),dtype={'block':str}).sort_values(REL+['s']).reset_index(drop=True)
    pd.testing.assert_frame_equal(*(read(d,'dates') for d in dirs),check_exact=True)
    tables=counts(*(read(d,'graph').set_index(REL+['s','ticker'],verify_integrity=True).sort_index() for d in dirs))
    OUT.mkdir(exist_ok=True,parents=True)
    for k,t in tables.items():
        dest=OUT/(k+'.csv')
        body=t.to_csv(index=False).encode()
        if dest.exists():
            if dest.read_bytes()!=body:
                raise ValueError('changed')
        else:
            with dest.open('xb') as f:
                f.write(body)
    print(tables['block'].to_string(index=False))


if __name__=='__main__':
    run()
