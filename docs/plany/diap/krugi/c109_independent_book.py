"""Own immutable107 full day/trade/W5 book and full6+9 metrics, explicitly reused."""
import numpy as np
import pandas as pd
from c107_independent_book import _one,best5_tables
from c107_independent_metrics import metrics,primary,portfolio,basic

INDEPENDENCE='Independent107 day/trade/metric reducers; no author book or metrics calls.'


def assemble(market,positions,*,legacy=False,trades=None):
    if len(positions)!=17 or set(positions)!=set(market['bumagi']):
        raise ValueError('fixed17 source positions required')
    for ticker,values in positions.items():
        x=np.asarray(values,float)
        if len(x)!=len(market['bary'][ticker]) or not np.isfinite(x).all() or (x<0).any() or (x>1).any():
            raise ValueError('invalid own long contract exposure')
        if not legacy and not np.isin(x,[0,1]).all():
            raise ValueError('new centre binary positions required')
    parts=[_one(t,market['bary'][t],positions[t]) for t in market['bumagi']]
    days=pd.concat([p[1] for p in parts],ignore_index=True)
    if trades is None:
        trades=pd.DataFrame([r for p in parts for r in p[3]],columns=['ticker','vhod','vyhod','storona',
            'ves','cena_vhoda','cena_vyhoda','barov','rezultat','prichina'])
    else:
        trades=trades.copy()
    trades['trade_id']=np.arange(len(trades))
    tables=dict(positions=pd.concat([p[0] for p in parts],ignore_index=True),dni=days,trades=trades,
        ledger=pd.concat([p[2] for p in parts],ignore_index=True),events=pd.DataFrame(columns=['ticker','signal_time']),
        rate=pd.DataFrame(dict(date=market['stavka'].index,rate=market['stavka'].values)))
    tables.update(best5_tables(days,trades))
    return tables


def score_result(result,strategy):
    return {name:metrics(view['market'],view['tables'],strategy) for name,view in result['views'].items()}
