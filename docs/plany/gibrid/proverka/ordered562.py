"""Reproduce the specified arithmetic order without changing the independent primary run."""
import krug562 as m
import numpy as np
import pandas as pd
import compare562 as checker
from pathlib import Path
from math import fsum

def normal(X,z,w):
    return np.einsum('ij,ik->jk',X,X*w[:,None]),np.einsum('ij,i->j',X,w*z)

def build(v,job,k):
    columns=list(m.WK[k])+[f'x{k}']
    rows=v[np.isfinite(v[columns]).all(1)]
    job['available'][k]=len(rows)
    if len(rows)<22 or job['c']<=0:return None
    r=(rows.rv.to_numpy()/rows.B.to_numpy())/(job['c']+job['d'])
    w=(1+r)/2;z=(r-1)/(1+r)
    X,param=m.old.prev.design(rows[columns].to_numpy())
    return dict(X=X,param=param,w=w,z=z,tp=rows.tp.to_numpy(),moment=normal(X,z,w))

def run():
    m.moment=normal;m.build=build;m.FINAL_APPROVED=True
    report=checker.read(m.ROOT/'deep_562/COEF.csv')
    _,pairs=m.final_history('extended')
    for cut in sorted(report.cut.unique()):
        m.fit(pairs,pd.Timestamp(cut))
        print('ordered',cut,flush=True)
    file=Path(__file__).with_name('COEF_ORDERED_562.csv')
    pd.DataFrame(m.COEF).to_csv(file,index=False,mode='x')
    checker.coef(file)

if __name__=='__main__':run()
