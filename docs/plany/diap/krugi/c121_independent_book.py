"""Explicit long-fractional assembler over frozen independent107 linear reducers."""
import numpy as np
import pandas as pd
from c107_independent_book import _one,best5_tables,score_result


def assemble(market,positions):
    if set(positions)!=set(market['bary']) or len(positions)!=17:raise ValueError('Fixed17 fractional book')
    for t,x in positions.items():
        a=np.asarray(x,float)
        if a.ndim!=1 or len(a)!=len(market['bary'][t]) or not np.isfinite(a).all() or (a<0).any() or (a>1).any():
            raise ValueError('Invalid fractional coefficient')
    pieces=[_one(t,market['bary'][t],positions[t]) for t in market['bumagi']]
    columns='ticker vhod vyhod storona ves cena_vhoda cena_vyhoda barov rezultat prichina'.split()
    trades=pd.DataFrame([r for p in pieces for r in p[3]],columns=columns);trades['trade_id']=np.arange(len(trades))
    days=pd.concat([p[1] for p in pieces],ignore_index=True)
    tables=dict(positions=pd.concat([p[0] for p in pieces],ignore_index=True),dni=days,trades=trades,
        rate=pd.DataFrame(dict(date=market['stavka'].index,rate=market['stavka'].values)))
    tables.update(best5_tables(days,trades))
    return tables
