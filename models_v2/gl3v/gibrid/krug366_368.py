"""Среднее полной RV, ограниченное среднее и отдельная масса хвоста."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from .krug360_362 import states,raw,training,split,sha,ROOT,card_path,save,source,warmup,ENDS,apply,run

PATH = ROOT/'early_366/CHOICE.json'
NAMES = ['P5','P22','P63']


def preflight():
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_states360.py',
                    'tests/gl3v_gibrid/test_means366.py'],check=True)
    subprocess.run([sys.executable,'-m',__name__,'--check'],check=True)
    buf = subprocess.check_output(['git','show','HEAD:'+str(PATH.relative_to(ROOT.parents[2]))],
                                  cwd=ROOT.parents[2])
    if buf!=PATH.read_bytes():
        raise ValueError('Выбор не закреплён')


def fit(p):
    r = (p.y/p.B).to_numpy()
    high = r>8
    excess = float((r[high]-8).mean()) if high.any() else 0.
    z = np.column_stack((np.minimum(r,8),r,high.astype(float)))
    def shrink(mask,prior,k):
        return (z[mask].sum(axis=0)+k*prior)/(mask.sum()+k)
    prior = z.mean(axis=0)
    table = {}
    groups = p.early_group.to_numpy()
    for t in sorted(p.ticker.unique()):
        own = p.ticker.eq(t).to_numpy()
        table[t] = {'-1':shrink(own,prior,22).tolist()}
        for g in range(4):
            center = shrink(groups==g,prior,17)
            table[t][str(g)] = shrink(own&(groups==g),center,22).tolist()
    return dict(table=table,excess=excess,high=int(high.sum()))


def means(p,item):
    t = np.empty((len(p),2,3))
    for (name,g),i in p.groupby(['ticker','early_group']).indices.items():
        tab = item['table'][name]
        t[i] = [tab['-1'],tab[str(g)]]
    t[:,:,2] = t[:,:,0]+t[:,:,2]*item['excess']
    if not np.isfinite(t).all() or (t<=0).any():
        raise ValueError('Среднее')
    return t


def early(year,h,n):
    end = f'{year}-12-31'
    panel = training(end,h)
    q = states(panel[panel.date.ge('2014-01-01')],raw(end),n-6)
    tr,va = split(q,year,n)
    remove = tr.ticker.eq('IRAO')&tr.tp.eq(pd.Timestamp('2015-01-20'))
    if remove.sum()!=1:
        raise ValueError('Проверить единицы IRAO')
    tr = tr[~remove]
    item = fit(tr)
    t = means(va,item)
    def score(i,j):
        z = va.y/(va.B*t[:,i,j])
        loss = (z-1-np.log(z)).groupby(va.ticker).mean()
        if len(loss)!=17 or not np.isfinite(loss).all():
            raise ValueError('Состав')
        return float(loss.mean())
    for j,key in enumerate(NAMES):
        a,b = score(0,j),score(1,j)
        item[key] = dict(base=a,conditional=b,active=b<a)
    item.update(ntrain=len(tr),nval=len(va),last_train=str(tr.tp.max().date()),
                first_val=str(va.date.min().date()))
    return item


def freeze(check):
    data = {period:{str(h):{str(n):early(y,h,n) for n in range(366,369)} for h in (1,5,22)}
            for period,y in [('full',2016),('T2019',2018)]}
    for key,values in data.items():
        for h,row in values.items():
            print(key,h,row['366']['high'],row['366']['excess'],
                  {n:[k for k in NAMES if s[k]['active']] for n,s in row.items()})
    data['card'] = sha(card_path(366))
    PATH.parent.mkdir(exist_ok=True)
    save(PATH,json.dumps(data,indent=2,allow_nan=False)+'\n',check)


def channels(t,j,active):
    if not active:
        return np.zeros((len(t),3))
    x = np.column_stack([np.log(t[:,1,0]/t[:,0,0]),np.log(t[:,1,j]/t[:,1,0]),
                         -np.log(t[:,0,j]/t[:,0,0])])
    same = t[:,1,j]==t[:,0,j]
    x[same,2] = -(x[same,0]+x[same,1])
    return x


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q = states(p,raw(ENDS[period]),n-6)
    item = json.loads(PATH.read_text())['T2019' if period=='T2019' else 'full'][str(h)][str(n)]
    t = means(q,item)
    out = {}
    for j,name in enumerate(NAMES):
        x = channels(t,j,item[name]['active'])
        a = x.sum(axis=1).clip(-np.log(2),np.log(2))
        out[name] = q.assign(B=a,x1=x[:,0],x2=x[:,1],x3=x[:,2],b1=1.,b2=1.,b3=1.,
                             **{f'H{n}_{name}':apply(q,a)})
    return out


def execute(n,check):
    run(n,check,NAMES,calculate,'полное и усечённое ожидания, после full и 2019')


if __name__=='__main__':
    freeze('--check' in sys.argv)
