"""К72–74. Отдельная ранняя валидация с разрывом по дате прогноза."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from . import puti
from .select66 import fit, signal, HS, ROOT
from .state66 import FEATURES, training

CARDS = [ROOT/'kartochki'/f for f in ('K72_74_krugi69_71.md','K72_74_utochnenie.md')]
EXTRA = {k: FEATURES[i]['C'] for i,k in enumerate('ABC',66)}


def digest():
    return hashlib.sha256(b''.join(p.read_bytes() for p in CARDS)).hexdigest()


def adjust(p,n):
    p = p.copy()
    if n==69:
        corp = pd.read_csv(puti.REPO/'data/corporate_actions.csv',
                           usecols=['ticker','date','factor','status'],parse_dates=['date'])
        mask = (corp.date.dt.year<2016)&corp.status.eq('applied')&corp.factor.notna()&corp.factor.ne(1)
        removals = corp.loc[mask,['ticker','date']]
        exclude = pd.MultiIndex.from_frame(p[['ticker','tp']]).isin(pd.MultiIndex.from_frame(removals))
        return p.loc[~exclude], {'removed':int(exclude.sum())}
    ratio = p.y/p.B
    if n==70:
        limits = float(ratio.quantile(.995))
        upper = limits
    elif n==71:
        log = np.log(ratio)
        med = log.groupby(p.ticker).median()
        mad = (log-p.ticker.map(med)).abs().groupby(p.ticker).median()
        limits = np.exp(med+4*1.4826*mad).to_dict()
        upper = p.ticker.map(limits)
    else:
        raise ValueError(n)
    changed = ratio > upper
    p['y'] = p.y.where(~changed,p.B*upper)
    return p, {'changed':int(changed.sum()),'limits':limits}


def validation_split(p,year):
    tr = p.loc[p.tp.dt.year.lt(year)]
    va = p.loc[p.tp.dt.year.eq(year)&p.date.dt.year.eq(year)]
    if not tr.tp.max()<va.date.min() or va.ticker.nunique()!=17 or tr.ticker.nunique()!=17:
        raise ValueError('Пересечение или неполный набор')
    return tr,va


def selection(n,tag):
    year = 2016 if tag=='full' else 2018
    totals = dict.fromkeys(EXTRA,0.)
    fitted, records, frames = {}, [], {}
    for h in HS:
        p = training(f'{year}-12-31',h)
        tr,va = validation_split(p,year)
        tr,robust = adjust(tr,n)
        frames[h] = p
        for spec, extra in EXTRA.items():
            m = dict(fit(tr,extra),robust=robust)
            fitted[h,spec] = m
            ratio = va.y/signal(va,m)
            value = (ratio-1-np.log(ratio)).groupby(va.ticker).mean().mean()
            totals[spec] += float(value)
            records.append(dict(h=h,spec=spec,m17=float(value),n=len(va),train=m,
                                first_origin=str(va.date.min().date())))
    if not np.isfinite(list(totals.values())).all():
        raise ValueError('Неопределённая валидационная оценка')
    winner = next(k for k in totals if totals[k] <= min(totals.values())+1e-10)
    coefficients = {}
    for h in HS:
        if tag=='full':
            tr,robust = adjust(frames[h],n)
            coefficients[str(h)] = dict(fit(tr,EXTRA[winner]),robust=robust)
        else:
            coefficients[str(h)] = fitted[h,winner]
    return dict(validation_year=year,totals=totals,chosen=winner,validation=records,models=coefficients)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    for n in (69,70,71):
        doc = ROOT/f'krug_{n}'
        doc.mkdir(exist_ok=True)
        path = doc/'SELECTION.json'
        if path.exists() and not args.check:
            raise FileExistsError(path)
        result = {tag:selection(n,tag) for tag in ('full','T2019')}
        result['card_sha256'] = digest()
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
