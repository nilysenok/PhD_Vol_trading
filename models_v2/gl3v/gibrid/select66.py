"""Выбор и фиксация моделей К69–71 без открытия тестовых метрик."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from . import puti
from .state66 import BASE, FEATURES, training

ROOT = puti.REPO/'docs/plany/gibrid'
CARD = ROOT/'kartochki/K69_71_krugi66_68.md'
HS = (1,5,22)


def matrix(p, model):
    a = p[model['columns']].fillna(0.).to_numpy(dtype=float)
    u = np.clip((a-model['mean'])/model['scale'],-5.,5.)
    return np.column_stack([np.ones(len(p)),u])


def objective(x,y,b):
    z = np.einsum('ij,j->i',x,b)
    return (y*np.exp(-z)+z).mean()+.01*np.sum(b[1:]**2)


def fit(p,extra):
    cols = BASE+extra
    raw = p[cols].fillna(0.).to_numpy(dtype=float)
    std = raw.std(axis=0)
    model = dict(columns=cols,mean=raw.mean(axis=0).tolist(),
                 scale=np.where(std<1e-10,1.,std).tolist(),
                 count=len(p),last_tp=p.tp.max().strftime('%Y-%m-%d'))
    x = matrix(p,model)
    y = (p.y/p.B).to_numpy()
    b = np.zeros(x.shape[1])
    penalty = np.diag([0.]+[.02]*len(cols))
    for _ in range(80):
        w = y*np.exp(-np.einsum('ij,j->i',x,b))
        g = np.mean((1-w[:,None])*x,axis=0)+np.einsum('ij,j->i',penalty,b)
        if abs(g).max() < 1e-10:
            break
        hessian = np.einsum('ij,ik,i->jk',x,x,w)/len(x)+penalty
        direction = np.linalg.solve(hessian,g)
        cost = objective(x,y,b)
        step = 1.
        while objective(x,y,b-step*direction)>cost+1e-14:
            step *= .5
            if step < 1e-10:
                raise ArithmeticError('Слишком малый шаг')
        b -= step*direction
    else:
        raise ArithmeticError('Не достигнут минимум')
    return dict(model,beta=b.tolist(),grad=float(abs(g).max()))


def signal(p,model):
    return p.B*np.exp(np.einsum('ij,j->i',matrix(p,model),model['beta']))


def split(p,year,n):
    tr = p.loc[p.tp.dt.year<year]
    val = p.loc[p.tp.dt.year==year]
    # Точное воспроизведение шести старых диагностических кругов.
    if n in (66,67,68,123,124,125):
        return tr,val
    val = val.loc[val.date.dt.year==year]
    if not tr.tp.max()<val.date.min() or not val.tp.gt(val.date).all():
        raise ValueError('Пересечение обучения и валидации')
    return tr,val


def selection(n, period, features=FEATURES, build=training, estimator=fit):
    year = 2016 if period=='full' else 2018
    totals = dict.fromkeys(features[n],0.)
    fitted, records, frames = {}, [], {}
    for h in HS:
        p = build(f'{year}-12-31',h)
        tr, va = split(p,year,n)
        if tr.ticker.nunique()!=17 or va.ticker.nunique()!=17:
            raise ValueError('Неполный набор бумаг')
        frames[h] = p
        for spec, extra in features[n].items():
            m = estimator(tr,extra)
            fitted[h,spec] = m
            ratio = va.y/signal(va,m)
            value = (ratio-1-np.log(ratio)).groupby(va.ticker).mean().mean()
            totals[spec] += float(value)
            records.append(dict(h=h,spec=spec,m17=float(value),n=len(va),train=m))
    if not np.isfinite(list(totals.values())).all():
        raise ValueError('Неопределённая валидационная оценка')
    winner = next(k for k in totals if totals[k] <= min(totals.values())+1e-10)
    coefficients = {str(h):estimator(frames[h],features[n][winner]) if period=='full'
                    else fitted[h,winner] for h in HS}
    return dict(validation_year=year,totals=totals,chosen=winner,validation=records,models=coefficients)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    for n in FEATURES:
        doc = ROOT/f'krug_{n}'
        doc.mkdir(exist_ok=True)
        path = doc/'SELECTION.json'
        if path.exists() and not args.check:
            raise FileExistsError(path)
        result = {tag:selection(n,tag) for tag in ('full','T2019')}
        result['card_sha256'] = hashlib.sha256(CARD.read_bytes()).hexdigest()
        body = json.dumps(result,indent=2,allow_nan=False)+'\n'
        if args.check:
            if path.read_text()!=body:
                raise ValueError('Решение не воспроизведено')
        else:
            path.write_text(body)
        for tag in ('full','T2019'):
            print(n,tag,result[tag]['chosen'],result[tag]['totals'])


if __name__=='__main__':
    main()
