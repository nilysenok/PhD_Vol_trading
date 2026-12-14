"""Replay only optimizer decisions of 499–500. No losses on evaluation years."""
import sys
import numpy as np
import pandas as pd
from . import initial499_solver as model
from .g005_outputs import ROOT,DATA

original = model.change


def replay(n,period,h):
    count = 0
    disagreements = []

    def compare(w,z,l,b,a,step,k):
        nonlocal count
        env = sys._getframe(1).f_locals
        x,share,g = (env[name] for name in ('x','share','g'))
        t = np.einsum('ij,j->i',x,b)
        jump = np.einsum('ij,j->i',x,step)
        bound = model.LIMIT
        shift = np.clip(jump,-bound-t,bound-t)-np.clip(0.,-bound-t,bound-t)
        delta = np.log1p(share*np.expm1(shift))
        other = original(w,z,delta,b,a,step,k)
        value = original(w,z,l,b,a,step,k)
        threshold = model.product(.25*g,step)
        count += 1
        if (value<=threshold)!=(other<=threshold):
            from .precise_change499 import precise
            exact = precise(x,env['y'],env['u'],env['cash'],w,b,a,step,k)
            if (other<=threshold)!=(exact<=threshold):
                raise ArithmeticError((value,other,threshold,exact))
            fit = sys._getframe(2).f_locals
            disagreements.append((str(fit['period']),len(x),int(k),int(env['_']),
                                  env['j'],float(value),float(other),float(threshold),exact))
        return value

    model.change = compare
    try:
        p = model.source(period,h)
        out = model.coefficients(p,model.design(p)[0],n)
        for k,b in out.items():
            dest = DATA/f'initial{n}/krug_{n}/H{n}_P{k}_{period}_h{h}.parquet'
            np.testing.assert_array_equal(pd.read_parquet(dest,columns=['b1','b2','b3']).values,b)
    finally:
        model.change = original
    print(n,period,h,count,len(disagreements),disagreements,flush=True)


if __name__=='__main__':
    for number in [499,500]:
        for label in ('full','T2019','extended'):
            for horizon in (1,5,22):
                replay(number,label,horizon)
