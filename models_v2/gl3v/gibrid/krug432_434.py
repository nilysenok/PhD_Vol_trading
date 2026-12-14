"""Hierarchical ordinary risk and joint forecast shortfalls."""
import subprocess
import sys
import numpy as np
import pandas as pd
from .krug315_317 import pooled,source,warmup,apply,run,K
from .krug360_362 import log_steps


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q',
                    'tests/gl3v_gibrid/test_breadth432.py'],check=True)


def state(p):
    z = p.rv/p.H152_P22
    wide = p.assign(z=z).pivot(index='tp',columns='ticker',values='z')
    if wide.shape[1]!=17 or not (np.isfinite(z)&(z>0)).all():
        raise ValueError('Неверные данные')
    past = wide.dropna().ge(4)
    cnt = past.sum(axis=1)
    pos = past.index.searchsorted(p.date,side='left')
    col = past.columns.get_indexer(p.ticker)
    own = np.vstack((np.zeros((1,17),bool),past.to_numpy()))[pos,col]
    g = 2*np.r_[4,np.digitize(cnt,[1,2,6])][pos]+own
    dates = np.r_[np.datetime64('NaT','ns'),past.index.to_numpy()][pos]
    count = p.tp.map(cnt)
    j = np.where((count>=6)&(z>=4),z-1,0.)
    return p.assign(G=g,U=0,source_date=dates),z,j,count.notna()


def evaluate(p,n):
    q,z,j,complete = state(p)
    values = {}
    for key in ['G','U']:
        for name,y,prior,mask in [('C',z-j,1.,complete),('P',(j>0)*1.,0.,complete),
                                  ('S',j,0.,complete&(j>0))]:
            values[key+name] = pooled(q,y,mask,prior,key)
    return combine(q,values,n,n-431)


def combine(q,values,n,stage):
    out = {}
    for k in K:
        c,r,s,c0,r0,s0 = [values[a][k] for a in ('GC','GP','GS','UC','UP','US')]
        t = np.column_stack((c0+r0*s0,c+r0*s0,c+r*s0,c+r*s))
        t[:,stage+1:] = t[:,[stage]]
        x = log_steps(t)
        b = x.sum(1).clip(-np.log(2),np.log(2))
        pred = apply(q,b)
        np.testing.assert_array_equal(pred[b==0],q.H152_P22[b==0])
        out[f'P{k}'] = q.assign(B=b,x1=x[:,0],x2=x[:,1],x3=x[:,2],b1=1.,b2=1.,b3=1.,
                               **{f'H{n}_P{k}':pred})
    return out


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return evaluate(p,n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'ширина недооценки после full и 2019')
