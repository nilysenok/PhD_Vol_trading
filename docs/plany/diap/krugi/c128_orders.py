"""One position per paper. No implicit calls to other policies."""
from itertools import combinations,groupby
import json
import math
import numpy as np
import pandas as pd
from c110_spec import deadline
from c116_orders import START,END,DECISIONS,ORDERS,LEDGER
from c128_spec import PAIRS
from c128_observe import AUDIT,SharedLoss,detail,STEP


class Paper:
    def __init__(self,ctx):
        self.b = ctx['bars']
        self.grid = pd.DatetimeIndex(self.b.vremya)
        self.x = np.zeros(len(self.b))
        n = ctx['standard']
        self.targets = pd.DatetimeIndex(n.vremya[n.close>=n.Wstd])
        self.entry = self.sale = -1
        self.consumed = True

    def available(self,i,d):
        return not self.x[i] and not (0<=self.sale<=i and self.grid[self.sale].normalize()==d)

    def filter_loss(self,e,name,audit):
        warning = -1
        if not self.consumed:
            i,j = self.entry,self.sale
            if not (0<=i<j<=e.bar):
                raise ValueError('Unfinished sale')
            purchase = float(self.b.open.iat[i])
            gross = math.log(float(self.b.open.iat[j])/purchase)
            value = gross+.87*math.fsum(self.b['div'].iloc[i+1:j+1])-.001
            if value<0:
                warning = int(j)
            self.consumed = True
        audit.append((e.ticker,e.bar,'memory',detail(sale=warning)))
        return warning>=0 and (name=='C128:LOSS-S5' or self.b.close.iat[e.bar]<purchase)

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
        due = cap
        if intraday:
            k = self.targets.searchsorted(self.grid[i])
            if k<len(self.targets):
                due = min(cap,self.targets[k]+STEP)
        j = int(self.grid.searchsorted(due))
        self.entry,self.sale,self.consumed = i,j,False
        self.x[i:j] = 1.
        for h,x in ((i,1.),(j,0.)):
            if h<len(self.grid):
                when = self.grid[h]
                reason = 'entry' if x else 'vwap' if when<cap else 'cap'
                ledger.append((e.ticker,h,when,1.-x,x,2*x-1.,.0005,float(self.b.open.iat[h]),e.source_id,reason,cap))
        return 'filled',i


def execute(contexts,tables,name,horizon,audit,prior):
    book = {t:Paper(ctx) for t,ctx in contexts.items()}
    paired = name in PAIRS
    history = SharedLoss(prior) if paired else None
    origins = {(t,json.loads(v)['last']):i for t,i,_,v in audit}
    ledger,orders,decisions = [],[],[]
    events = tables['events'].sort_values(['signal_time','ticker'])
    for at,rows in groupby(events.itertuples(),key=lambda e:e.signal_time):
        batch,why = {},{}
        for e in rows:
            t,d = e.ticker,e.signal_date
            if t in batch:
                raise ValueError('Duplicate decision')
            batch[t] = e
            first = origins[t,e.bar] if e.reason=='day' else e.bar
            if d.year<2015:
                why[t] = 'warmup'
            elif not (book[t].available(first,d) and book[t].available(e.bar,d)):
                why[t] = 'occupied_or_closed_day'
            elif e.strategy=='S5' and not paired and book[t].filter_loss(e,name,audit):
                why[t] = 'loss'
        if paired:
            for a,b in combinations(sorted(batch.keys()-why.keys()),2):
                win,text = history.edge(a,b,at.normalize(),name)
                audit.append((a,batch[a].bar,'pair',text))
                if win:
                    why[a if win==b else b] = 'conflict'
        for t,e in batch.items():
            decisions.append((t,e.source_id,e.bar,at,'source',t not in why,why.get(t,'selected')))
            if t not in why:
                orders.append((t,e.source_id,e.bar,*book[t].order(e,horizon,ledger)))
    tables.update(audit=pd.DataFrame(audit,columns=AUDIT),ledger=pd.DataFrame(ledger,columns=LEDGER),
        decisions=pd.DataFrame(decisions,columns=DECISIONS).astype({'selected':bool}),
        orders=pd.DataFrame(orders,columns=ORDERS))
    return {t:b.x for t,b in book.items()}
