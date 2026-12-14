"""Перенос раннего направления с обновлением только интенсивности."""
import hashlib
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from .krug345_347 import (training,inputs,split,COLS,robust_fit,PATH,select,source,
                          warmup,run,ROOT,ENDS,save,card_path,transform)
from .krug150_152 import sums
from .krug186_188 import apply

BETA = ROOT/'early_348/BETA.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def estimate(end,h):
    p = training(end,h)
    q,x = inputs(p[p.date.ge('2014-01-01')].reset_index(drop=True),h,end)
    result = {}
    for i in range(3):
        q[COLS] = x[:,:,i]
        tr,_ = split(q,int(end[:4]),348+i)
        fit = robust_fit(tr,COLS)
        result[str(348+i)] = fit['beta'][-3:]
    return result


def freeze(check):
    select(True)
    rows = {period:{str(h):estimate(end,h) for h in (1,5,22)}
            for period,end in [('full','2016-12-31'),('T2019','2018-12-31')]}
    rows.update(card=sha(card_path(348)),choice=sha(PATH))
    BETA.parent.mkdir(exist_ok=True)
    save(BETA,json.dumps(rows,allow_nan=False,indent=2)+'\n',check)


def trust(p,u):
    y = (p.rv/p.H152_P22).clip(1/8,8).to_numpy()-1
    terms = np.column_stack((u*y,u**2))
    s,q = sums(p,terms)
    a = ((1+s)/(1+q)).clip(0,1)
    s,q = sums(p,terms,('ticker',))
    return {'P5':np.ones_like(u),'P22':a,'P63':((a+s)/(1+q)).clip(0,1)}


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,block = inputs(p,h,ENDS[period])
    key = 'T2019' if period=='T2019' else 'full'
    choice = json.loads(PATH.read_text())[key][str(h)][str(n-3)]
    x = transform(block[:,:,n-348],choice)
    beta = np.array(json.loads(BETA.read_text())[key][str(h)][str(n)])
    u = (x*beta).sum(axis=1).clip(-np.log(2),np.log(2))
    result = {}
    for name,a in trust(q,u).items():
        b = a[:,None]*beta
        j = a*u
        result[name] = q.assign(B=j,trust=a,u=u,x1=x[:,0],x2=x[:,1],x3=x[:,2],
            b1=b[:,0],b2=b[:,1],b3=b[:,2],**{f'H{n}_{name}':apply(q,j)})
    return result


def execute(n,check):
    root = ROOT.parents[2]
    buf = subprocess.check_output(['git','show','HEAD:'+str(BETA.relative_to(root))],cwd=root)
    meta = json.loads(buf)
    if buf!=BETA.read_bytes() or meta['card']!=sha(card_path(348)) or meta['choice']!=sha(PATH):
        raise ValueError('Коэффициенты не зафиксированы')
    run(n,check,['P5','P22','P63'],calculate,'направление раннего эффекта, после full и 2019')


if __name__=='__main__':
    freeze('--check' in sys.argv)
