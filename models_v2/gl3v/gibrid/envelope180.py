"""Диагностическая граница для всех смесей на каждой строке."""
import argparse

import numpy as np
import pandas as pd

from .g005_outputs import DATA,ROOT,write_csv
from .paket_h37_core import KEY,PERIODS


def decompose(p,low,high):
    y = p.rv.to_numpy()
    if not ((y>0)&(low>0)&(high>=low)&np.isfinite(low+high+y)).all():
        raise ValueError('Шкала')
    if p.ticker.nunique()!=17 or p.duplicated(['ticker','date']).any():
        raise ValueError('Охват')
    w = 1/(17*p.groupby('ticker').rv.transform('size'))
    z = y/np.clip(y,low,high)
    loss = w*(z-1-np.log(z))
    t = pd.DataFrame(dict(ticker=p.ticker,lower=loss,under=loss*(y>high),over=loss*(y<low),
                          under_share=w*(y>high),over_share=w*(y<low)))
    return t.groupby('ticker').sum()


def diagnostic(period,h):
    p = None
    for i in range(182,146,-1):
        rules = pd.read_csv(ROOT/f'krug_{i}/REZ.csv').pravilo.unique()
        if len(rules)!=3:
            raise ValueError('Состав')
        for rule in rules:
            d = pd.read_parquet(DATA/f'krug_{i}/{rule}_{period}_h{h}.parquet',columns=KEY+[rule])
            v = d[rule].to_numpy()
            if p is None:
                p = d[KEY]
                low = high = v
            else:
                pd.testing.assert_frame_equal(p,d[KEY],check_exact=True)
                low,high = np.minimum(low,v),np.maximum(high,v)
        if i in (150,147):
            t = decompose(p,low,high)
            yield t.reset_index().assign(start=i,period=period,h=h,rules=3*(183-i))


def main(check):
    dest = ROOT/'review_180'
    t = pd.concat([v for period in PERIODS for h in (1,5,22) for v in diagnostic(period,h)],ignore_index=True)
    s = t.groupby(['start','period','h','rules']).sum(numeric_only=True).reset_index()
    if (len(s),len(t))!=(18,306):
        raise ValueError('Число строк')
    write_csv(dest/'ENVELOPE.csv',s,check)
    write_csv(dest/'ENVELOPE_PAPERS.csv',t,check)
    write_csv(dest/'ENVELOPE_REGISTER.csv',pd.DataFrame([dict(diagnostics=18,papers=306,new_forecasts=0)]),check)
    print(s[['start','period','h','lower','under','over']].to_string(index=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    main(parser.parse_args().check)
