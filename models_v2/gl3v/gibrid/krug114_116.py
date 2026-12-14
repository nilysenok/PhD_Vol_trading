"""Два уровня поправки, единая сетка созревших дат."""
import argparse

import numpy as np
import pandas as pd

from .g005_outputs import run
from .krug108_110 import anchor,WINDOWS


def observations(p,n):
    if p.duplicated(['tp','ticker']).any() or not p.tp.gt(p.date).all():
        raise ValueError('Нарушена структура дат')
    e = p.assign(e=p.rv/p.P).pivot(index='tp',columns='ticker',values='e').sort_index()
    e = e.loc[e.count(axis=1)>=12]
    limited = e.clip(.25,4)
    a = e.median(axis=1).clip(.25,4) if n==115 else limited.mean(axis=1)
    if n==116:
        log = np.log(limited)
        other = log.rsub(log.sum(axis=1),axis=0).div(log.count(axis=1)-1,axis=0)
        u = np.exp((log-other).clip(-np.log(4),np.log(4)))
    else:
        u = e.div(a,axis=0).clip(.25,4)
    return a,u


def predict(p,n):
    a,u = observations(p,n)
    i = a.index.searchsorted(p.date,side='left')
    j = u.columns.get_indexer(p.ticker)
    if (j<0).any():
        raise ValueError('Потерян столбец бумаги')
    result = {}
    for k in WINDOWS:
        g = np.r_[1.,np.sqrt(a.rolling(k).mean().fillna(1.))][i]
        sz = u.notna().astype(float).rolling(k).sum().fillna(0.)
        numer = u.fillna(0.).rolling(k).sum().fillna(0.)
        individual = (8+numer)/(8+sz)
        s = np.vstack([np.ones(len(u.columns)),individual.to_numpy()])[i,j]
        m = g*np.sqrt(s)
        result[f'N{k}'] = p.assign(G=g,S=s,M=m,**{f'H{n}_N{k}':m*p.P})
    return result


def calculate(base,period,h,n):
    return predict(base.assign(P=anchor(base,period,h)),n)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=(114,115,116))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    run(args.n,args.check,[f'N{k}' for k in WINDOWS],calculate,'два уровня ошибки, идея после full и 2019')
