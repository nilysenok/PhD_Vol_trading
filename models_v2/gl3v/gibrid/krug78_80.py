"""Два уравнения для общего масштаба и относительного движения бумаги."""
import argparse
import hashlib
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from . import g005_outputs as outputs
from .krug75_77 import ENDS
from .select66 import fit, signal
from .select69 import ROOT, HS, validation_split, adjust
from .state66 import source, design, training, BASE, KEY

CARD = ROOT/'kartochki/K81_83_krugi78_80.md'
PART = ['am','pm','down','jump_share']
EXTRA = {78:([],[]),79:(['q','breadth'],PART),
         80:([f'M_{k}' for k in PART]+['joint'],['rel_m','rel_q','rel_down'])}


def features(raw,keys):
    grid = pd.MultiIndex.from_product([raw.ticker.unique(),keys.date.unique()],
                                      names=KEY).to_frame(index=False)
    x = design(raw,grid)
    med = x.groupby('date')[BASE+PART].transform('median').fillna(0.)
    x = pd.concat([x,med.add_prefix('M_')],axis=1)
    x['joint'] = med.down*med.d1
    for k in ('m','q','down'):
        x['rel_'+k] = (x.d1-med.d1)*(med.d1 if k=='m' else x[k])
    return keys[KEY].merge(x,on=KEY,how='left',validate='one_to_one')


@lru_cache(None)
def learn(year,h):
    end = f'{year}-12-31'
    p = training(end,h)
    x = features(source(end),p)
    return x.join(p[['tp','y']].reset_index(drop=True))


def split(p):
    market = p.assign(**{k:p['M_'+k] for k in BASE},B=1.)
    relative = p.assign(**{k:p[k]-p['M_'+k] for k in BASE},B=1.)
    return market,relative


def models(tr,n,spec):
    r = tr.y/tr.B
    group = r.groupby(tr.date)
    if spec=='C':
        common = np.exp(np.log(r).groupby(tr.date).transform('mean'))
    else:
        common = group.transform('mean' if spec=='A' else 'median')
    market,individual = split(tr)
    market = market.assign(y=common).drop_duplicates('date')
    individual = individual.assign(y=r/common)
    return fit(market,EXTRA[n][0]),fit(individual,EXTRA[n][1])


def predict(x,params):
    market,individual = split(x)
    g = signal(market,params[0])
    r = signal(individual,params[1])
    s = (x.B*g*r).where(np.isfinite(x[BASE]).all(axis=1))
    return g,r,s


def select(year,n):
    totals = dict.fromkeys('ABC',0.)
    records = []
    for h in HS:
        tr,va = validation_split(learn(year,h),year)
        tr,removed = adjust(tr,69)
        for spec in totals:
            params = models(tr,n,spec)
            z = va.y/predict(va,params)[2]
            if not (np.isfinite(z)&z.gt(0)).all():
                raise ValueError('Недопустимый прогноз')
            score = float((z-1-np.log(z)).groupby(va.ticker).mean().mean())
            totals[spec] += score
            records.append(dict(h=h,spec=spec,m17=score,n=len(va),train=len(tr),
                                last_target=str(tr.tp.max()),first_origin=str(va.date.min()),**removed))
    chosen = next(k for k in totals if totals[k]<=min(totals.values())+1e-10)
    fitted = {}
    for h in HS:
        tr,_ = adjust(learn(2016 if year==2016 else 2017,h),69)
        fitted[str(h)] = list(models(tr,n,chosen))
    return dict(validation_year=year,totals=totals,chosen=chosen,validation=records,models=fitted)


@lru_cache(None)
def frozen(n):
    p = json.loads((ROOT/f'krug_{n}/SELECTION.json').read_text())
    if p['card_sha256'] != hashlib.sha256(CARD.read_bytes()).hexdigest() or p['round']!=n:
        raise ValueError('Нарушена фиксация')
    return p


def calculate(p,period,h,n):
    params = frozen(n)['T2019' if period=='T2019' else 'full']['models'][str(h)]
    if any(pd.Timestamp(m['last_tp'])>=p.date.min() for m in params):
        raise ValueError('Пересечение дат')
    x = features(source(ENDS[period]),p)
    p['observed'] = x.observed
    p['G'],p['R'],p['S'] = predict(x,params)
    p[f'H{n}_V'] = p.baseline_reference + .25*(p.S.fillna(p.baseline)-p.baseline)
    return {'V':p}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=(78,79,80))
    parser.add_argument('--select',action='store_true')
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    n = args.n
    if args.select:
        path = ROOT/f'krug_{n}/SELECTION.json'
        path.parent.mkdir(exist_ok=True)
        obj = dict(round=n,card_sha256=hashlib.sha256(CARD.read_bytes()).hexdigest(),
                   full=select(2016,n),T2019=select(2018,n))
        if args.check:
            if frozen(n)!=obj:
                raise ValueError('Расхождение отбора')
        else:
            with path.open('x') as f:
                json.dump(obj,f,ensure_ascii=False,indent=2)
                f.write('\n')
        print(n,obj['full']['chosen'],obj['T2019']['chosen'])
    else:
        outputs.run(n,args.check,['V'],calculate,'две части риска',selected=frozen(n))


if __name__=='__main__':
    main()
