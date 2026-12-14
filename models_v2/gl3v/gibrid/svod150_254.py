"""Сводка существующих оценок без повторной настройки."""
import argparse
import pandas as pd

from .planki_g004 import ROOT,KEYS,GOAL,summary,read,indexed
from .round_report import save


def collect(last=254):
    keys = KEYS+[(s,h) for s in ('full_bez2022','extended') for h in (1,5,22)]
    base = indexed(read(ROOT/'krug_152/REZ.csv'),'H152_P22',KEYS)
    rows = []
    for n in range(150,last+1):
        scores = read(ROOT/f'krug_{n}/REZ.csv')
        for rec in summary(n):
            entries = indexed(scores,rec['rule'],keys)
            if any(row['n']!=ref['n'] for row,ref in zip(entries,base)):
                raise ValueError('Число наблюдений')
            levels = {f'{s}_h{h}':float(r['m17']) for (s,h),r in zip(keys,entries)}
            delta = {'delta_'+k:v-float(b['m17']) for (k,v),b in zip(levels.items(),base)}
            d = list(delta.values())
            hit = [v<=g for v,g in zip(levels.values(),GOAL)]
            rows.append(dict(**rec,**levels,**delta,better=sum(x<0 for x in d),
                             worse=sum(x>0 for x in d),equal=d.count(0.),
                             improve_full=max(d[:3])<0,improve_test=max(d[3:])<0,
                             improve_all=max(d)<0,goals_full=sum(hit[:3]),goals_test=sum(hit[3:])))
    frame = pd.DataFrame(rows)
    if len(frame)!=3*(last-149) or not frame.rule.is_unique or frame.isna().any(axis=None):
        raise ValueError('Покрытие')
    return frame


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--last',type=int,default=254)
    args = cli.parse_args()
    a = collect(args.last)
    save(ROOT/f'SVOD_150_{args.last}.csv',a.to_csv(index=False),args.check)
    print(a.select_dtypes('bool').sum())
    print(a.groupby(['goals_full','goals_test']).size())
    print(a.groupby('better').size())
