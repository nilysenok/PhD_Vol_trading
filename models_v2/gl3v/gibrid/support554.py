"""Count observable K557 inputs on registered request keys, without using outcomes."""
import sys
import pandas as pd
from . import risk554 as r
from .krug513_515 import ENDS, boundary
from .g005_outputs import DATA


def coverage():
    params = pd.read_csv(r.ROOT/'deep_554/COEF.csv').query("model=='U'").set_index(['cut','h','ticker'])
    for period in ('full','T2019','extended'):
        x = r.prepare(ENDS[period])[0]
        for h in (1,5,22):
            p = pd.read_parquet(DATA/'krug_554'/f'H554_P5_{period}_h{h}.parquet', columns=['date','ticker'])
            q = p.merge(x[r.mem.KEY+r.FEATURES],on=r.mem.KEY,how='left',validate='one_to_one')
            if len(q)!=len(p):
                raise ValueError('query support')
            for quarter,g in q.groupby(q.date.dt.to_period('Q')):
                cut = str(boundary(period,quarter).date())
                ready = g.ticker.map(params.loc[(cut,h),'n']).ge(22)
                valid = r.support(g)
                take = g.loc[valid & ready]
                yield dict(period=period,h=h,quarter=str(quarter),cut=cut,n=len(g),
                           grid=int(valid.sum()),active=len(take),
                           names=take.ticker.nunique(),dates=take.date.nunique())


if __name__ == '__main__':
    data = pd.DataFrame(coverage())
    r.day.save(r.ROOT/'deep_554/SUPPORT.csv',data.to_csv(index=False),'--check' in sys.argv)
    print(data.groupby(['period','h'])[['n','grid','active','dates']].sum())
