"""Проверка покрытия и единиц скачков без оценки прогнозов."""
import numpy as np
import pandas as pd
from .state66 import source as raw
from .krug159_161 import source,ENDS


def paired(p,end):
    if pd.Timestamp(end)>pd.Timestamp('2026-02-03'):
        raise ValueError('Граница данных')
    a = raw(end)[['ticker','date','rv','jump']].rename(columns={'date':'tp','rv':'check'})
    return p[['ticker','tp','rv']].merge(a,on=['ticker','tp'],how='left',validate='one_to_one')


def check(p):
    return {'n':len(p),'missing':int((~np.isfinite(p[['check','jump']])).any(axis=1).sum()),
            'rv_diff':int(p.rv.ne(p.check).sum()),'negative':int(p.jump.lt(0).sum()),
            'above':int(p.jump.gt(p.check).sum())}


def target(p):
    a = paired(p,p.tp.max().strftime('%Y-%m-%d'))
    if any(v for k,v in check(a).items() if k!='n'):
        raise ValueError('Разметка скачков')
    return a.jump.to_numpy()


def collect():
    out = []
    for period,end in ENDS.items():
        for h in (1,5,22):
            p = source(period,h)
            a = paired(p,end)
            if not a.jump.isna().eq(a.tp.gt(pd.Timestamp(end))).all():
                raise ValueError('Пропуски до конца периода')
            out.append(dict(period=period,h=h,cut='forecast',**check(a)))
            target(p)
            out.append(dict(period=period,h=h,cut='target',**check(paired(p,p.tp.max()))))
    for end in ('2016-12-31','2018-12-31'):
        p = raw(end).loc[lambda x:x.date.ge('2014-01-01')]
        out.append(dict(period=end,h=0,cut="history",**check(p.assign(check=p.rv))))
    return pd.DataFrame(out)


if __name__=='__main__':
    print(collect().to_string(index=False))
