"""Ранняя валидация состояния к закрытию."""
import argparse
import hashlib
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from .g005_outputs import run
from .krug111_113 import indicators_until
from .krug120_122 import history_until,source,ENDS,KEY,layers,multiplier,anchor
from .select66 import selection, signal, ROOT, fit
from .state66 import design,BASE

SIZES = (1,5,22,63)
B = [f'{s}{k}' for s in 'jm' for k in SIZES]
OPTIONS = dict(A=B[:3],B=B,C=B+['up','up2','slope'])
OLD = ROOT/'kartochki/K126_128_krugi123_125.md'


def card(n):
    if n>=129:
        return ROOT/"kartochki/K132_134_krugi129_131.md"
    return OLD if n<=125 else ROOT/'kartochki/K129_131_krugi126_128.md'


def features(x,j):
    for k in SIZES:
        z = pd.concat({t:v.dropna().rolling(k).mean() for t,v in j.items()},names=KEY)
        x[f'j{k}'] = np.log(z.reindex(pd.MultiIndex.from_frame(x[KEY])).to_numpy()/x.B)
        group = x.groupby('date')[f'j{k}']
        x[f'm{k}'] = group.transform('median').where(group.transform('count')>=12)
    x['up'] = (x.j1-x.j22).clip(lower=0)
    x['up2'] = x.up**2
    x['slope'] = x.j5-x.j63
    return x


@lru_cache(None)
def frame(end,n):
    n = 123+(n-123)%3
    raw = source(end)
    j = indicators_until(end,112) if n==125 else {
        t:pair[0] for t,pair in history_until(end,120 if n==123 else 122).items()}
    return features(design(raw,raw[KEY]),j)


def training(end,h,n):
    x = frame(end,n).copy()
    y = source(end).groupby('ticker')[['date','rv']].shift(-h)
    x['tp'],x['y'] = y.date,y.rv
    ok = np.isfinite(x[BASE]).all(axis=1)&x.y.gt(0)&np.isfinite(x.y)&x.tp.le(pd.Timestamp(end))
    return x.loc[ok].copy()


def bounded(p):
    if p.duplicated(['tp','ticker']).any():
        raise ValueError('Повторы целевых наблюдений')
    ratios = (p.y/p.B).groupby(p.tp)
    scale = ratios.transform('median').clip(lower=1).where(ratios.transform('count')>=12,1.)
    return p.assign(y=np.minimum(p.y,8*p.B*scale))


def robust_fit(p,extra):
    return fit(bounded(p),extra)


def choose(n,path,check):
    def build(end,h):
        return training(end,h,n)
    sel = {p:selection(n,p,{n:OPTIONS},build,robust_fit if n>=129 else fit) for p in ('full','T2019')}
    sel['card_sha256'] = hashlib.sha256(card(n).read_bytes()).hexdigest()
    body = json.dumps(sel,indent=2,allow_nan=False)+'\n'
    if check:
        if path.read_text()!=body:
            raise ValueError('Не совпал выбор')
    else:
        path.parent.mkdir(exist_ok=True)
        with path.open('x') as out:
            out.write(body)
    print(n,sel['full']['chosen'],sel['T2019']['chosen'])


def compute(n,sel,check):
    if sel['card_sha256']!=hashlib.sha256(card(n).read_bytes()).hexdigest():
        raise ValueError('Изменена карточка')

    def calculate(base,period,h,n):
        x = base[KEY].merge(frame(ENDS[period],n),on=KEY,how='left',validate='one_to_one')
        model = sel['T2019' if period=='T2019' else 'full']['models'][str(h)]
        s = signal(x,model).where(np.isfinite(x[BASE]).all(axis=1))
        v,d = layers(base,period,h)
        p = base.assign(P=anchor(base,period,h),V=v,D=d,S=s)
        m = multiplier(p,s)
        return {'V':p.assign(M=m,**{f'H{n}_V':m*p.P})}
    run(n,check,['V'],calculate,'ранний выбор свечей',sel)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=range(123,132))
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--select',action='store_true')
    args = parser.parse_args()
    path = ROOT/f'krug_{args.n}/SELECTION.json'
    if args.select:
        choose(args.n,path,args.check)
    else:
        compute(args.n,json.loads(path.read_text()),args.check)
