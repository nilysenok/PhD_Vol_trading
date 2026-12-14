"""Библиотеки прошлых состояний. Отбор и оценка запускаются раздельно."""
import argparse
import hashlib
import json
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from . import g005_outputs as outputs
from .select69 import ROOT, HS, validation_split, adjust
from .state66 import source, design, training, BASE

CARD = ROOT/'kartochki/K78_80_krugi75_77.md'
A = ['d1','d5','d22']
COLS = dict(A=A,B=A+['m','q','breadth'],C=A+['am','pm','down','jump_share'])
ENDS = dict(full='2025-12-31',T2019='2019-12-31',extended='2026-02-03')


def nearest(x,y,q,k):
    if not len(x):
        raise ValueError('Пустая библиотека')
    if len(x)<=k:
        return np.full(len(q),y.mean())
    tree = cKDTree(x)
    d,idx = tree.query(q,k=k+1)
    result = y[idx[:,:k]].mean(axis=1)
    for i in np.flatnonzero(d[:,k]<=d[:,k-1]+1e-12):
        result[i] = y[tree.query_ball_point(q[i],d[i,k-1]+1e-12)].mean()
    return result


def estimate(tr,test,spec,n):
    if not tr.tp.max()<test.date.min():
        raise ValueError('Заглядывание вперёд')
    cols = COLS[spec]
    x,q = [np.nan_to_num(f[cols].to_numpy(float),posinf=0.,neginf=0.) for f in (tr,test)]
    y = (tr.y/tr.B).to_numpy()
    groups = tr.groupby('ticker').indices
    if len(groups)!=17:
        raise ValueError('Неполная библиотека')
    if n==75:
        out = np.full(len(q),np.nan)
        for ticker,j in test.groupby('ticker').indices.items():
            i = groups[ticker]
            scale = x[i].std(axis=0)
            scale[scale==0] = 1
            out[j] = nearest(x[i]/scale,y[i],q[j]/scale,32)
    else:
        scale = x.std(axis=0)
        scale[scale==0] = 1
        x,q = x/scale,q/scale
        if n==76:
            out = nearest(x,y,q,128)
        else:
            out = np.mean([nearest(x[i],y[i],q,8) for i in groups.values()],axis=0)
    return (out*test.B).where(np.isfinite(test[BASE]).all(axis=1))


def select(year,n):
    totals = dict.fromkeys(COLS,0.)
    records = []
    for h in HS:
        tr,va = validation_split(training(f'{year}-12-31',h),year)
        tr,removed = adjust(tr,69)
        for spec in COLS:
            z = va.y/estimate(tr,va,spec,n)
            if not (np.isfinite(z)&z.gt(0)).all():
                raise ValueError('Недопустимый прогноз')
            score = float((z-1-np.log(z)).groupby(va.ticker).mean().mean())
            totals[spec] += score
            records.append(dict(h=h,spec=spec,m17=score,n=len(va),train=len(tr),
                                last_target=str(tr.tp.max()),first_origin=str(va.date.min()),**removed))
    chosen = next(k for k in totals if totals[k]<=min(totals.values())+1e-10)
    return dict(validation_year=year,totals=totals,chosen=chosen,validation=records)


@lru_cache(None)
def frozen(n):
    p = json.loads((ROOT/f'krug_{n}/SELECTION.json').read_text())
    if p['card_sha256'] != hashlib.sha256(CARD.read_bytes()).hexdigest() or p['round']!=n:
        raise ValueError('Нарушена фиксация')
    return p


def calculate(p,period,h,n):
    test = period=='T2019'
    spec = frozen(n)['T2019' if test else 'full']['chosen']
    tr,_ = adjust(training('2017-12-31' if test else '2016-12-31',h),69)
    x = design(source(ENDS[period]),p)
    p['observed'] = x.observed
    p['S'] = estimate(tr,x,spec,n)
    p[f'H{n}_V'] = p.baseline_reference + .25*(p.S.fillna(p.baseline)-p.baseline)
    return {'V':p}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=(75,76,77))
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
        outputs.run(n,args.check,['V'],calculate,'аналоги',selected=frozen(n))


if __name__=='__main__':
    main()
