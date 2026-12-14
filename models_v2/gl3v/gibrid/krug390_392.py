"""Отключение переоценки фона при неизменных параметрах всех сравнений."""
import subprocess
import sys
import numpy as np
import pandas as pd

from .krug387_389 import phases, source, target, history, warmup, run, log_steps
from .krug315_317 import components, apply


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_phases387.py',
                    'tests/gl3v_gibrid/test_paths390.py'],check=True)


def paths(q,key):
    if key not in ('P5','P22','P63'):
        raise ValueError(key)
    prob = q.prob0 if key=='P63' else q.prob
    size = q.sizeJ0 if key=='P5' else q.sizeJ
    start = q.normal0+q.prob0*q.sizeJ0
    return np.column_stack((start,start,q.normal0+prob*q.sizeJ0,q.normal0+prob*size))


def risks(q,jump,n):
    p = q.assign(**{k:d[22] for k,d in components(q,jump)})
    out = {}
    for key in ('P5','P22','P63'):
        t = paths(p,key)
        x = log_steps(t)
        j = np.log(t[:,3]/t[:,0]).clip(-np.log(2),np.log(2))
        np.testing.assert_allclose(x.sum(axis=1).clip(-np.log(2),np.log(2)),j,atol=1.e-14)
        out[key] = p.assign(B=j,x1=x[:,0],x2=x[:,1],x3=x[:,2],b1=1.,b2=1.,b3=1.,
                            **{f'H{n}_{key}':apply(p,j)})
    return out


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return risks(phases(p,h,history(period,n-9)),target(p),n)


def execute(n,check):
    run(n,check,['P5','P22','P63'],calculate,'только скачковая часть k22 после full и 2019')
