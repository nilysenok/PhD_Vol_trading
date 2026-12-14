"""One position per paper. No implicit calls to other policies."""
import numpy as np
import pandas as pd
from c110_spec import deadline
from c116_orders import START,END,DECISIONS,ORDERS,LEDGER
from c130_observe import AUDIT


class Paper:
    def __init__(self,ctx):
        self.b = ctx['bars']
        self.grid = pd.DatetimeIndex(self.b.vremya)
        self.x = np.zeros(len(self.b))
        self.sale = -1

    def available(self,i,d):
        return not self.x[i] and not (0<=self.sale<=i and self.grid[self.sale].normalize()==d)

    def order(self,e,horizon,ledger):
        day = e.signal_date
        intraday = e.reason=='day'
        start,stop = (e.signal_time,day+pd.Timedelta(minutes=1070)) if intraday else (day+START,day+END)
        i = int(self.grid.searchsorted(start))
        if i==len(self.grid) or self.grid[i]>=stop:
            return ('expired' if horizon>=stop else 'pending'),-1
        if self.b.zapret_div.iat[i]:
            return 'div',i
        cap = day+pd.Timedelta(hours=18) if intraday else deadline(self.grid[i],e.strategy)
        j = int(self.grid.searchsorted(cap))
        self.sale = j
        self.x[i:j] = 1.
        for h,x in ((i,1.),(j,0.)):
            if h<len(self.grid):
                when = self.grid[h]
                reason = 'entry' if x else 'cap'
                ledger.append((e.ticker,h,when,1.-x,x,2*x-1.,.0005,float(self.b.open.iat[h]),e.source_id,reason,cap))
        return 'filled',i


def execute(contexts,tables,name,horizon,audit):
    book = {t:Paper(ctx) for t,ctx in contexts.items()}
    ledger,orders,decisions = [],[],[]
    events = tables['events'].sort_values(['signal_time','ticker'])
    if events.duplicated(['ticker','signal_time']).any():
        raise ValueError('Duplicate decision')
    for e in events.itertuples():
        t,d = e.ticker,e.signal_date
        why = 'selected'
        if d.year<2015:
            why = 'warmup'
        elif not book[t].available(e.bar,d):
            why = 'occupied_or_closed_day'
        decisions.append((t,e.source_id,e.bar,e.signal_time,'source',why=='selected',why))
        if why=='selected':
            orders.append((t,e.source_id,e.bar,*book[t].order(e,horizon,ledger)))
    tables.update(audit=pd.DataFrame(audit,columns=AUDIT),ledger=pd.DataFrame(ledger,columns=LEDGER),
        decisions=pd.DataFrame(decisions,columns=DECISIONS).astype({'selected':bool}),
        orders=pd.DataFrame(orders,columns=ORDERS))
    return {t:b.x for t,b in book.items()}
