"""Deferred C116 entries. Signals cannot inspect the next open before selection."""
import numpy as np
import pandas as pd
from c110_spec import deadline

LEDGER = 'ticker bar timestamp old_x x delta_x fee price source_id reason cap'.split()
DECISIONS = 'ticker source_id bar decision_time action selected reason'.split()
ORDERS = 'ticker source_id bar status open_bar'.split()
START, END = pd.Timedelta(minutes=1100),pd.Timedelta(minutes=1140)


def settle(frame, times, event, horizon):
    day = event.signal_date
    i = times.searchsorted(day+START)
    if i==len(frame) or times[i]>=day+END:
        return ('expired' if horizon>=day+END else 'pending'),-1
    if 'zapret_div' in frame and frame.zapret_div.iat[i]:
        return 'div',int(i)
    return 'filled',int(i)


def execution(contexts,strategy,tables,horizon):
    events = tables['events']
    ledger,decisions,orders = [],[],[]
    positions = {}
    for ticker,ctx in contexts.items():
        frame = ctx['bars']
        time = pd.DatetimeIndex(frame.vremya)
        position = positions[ticker] = np.zeros(len(time))
        last_sale = -1
        for e in events.loc[events.ticker==ticker].itertuples():
            blocked = position[e.bar]>0 or (0<=last_sale<=e.bar and time[last_sale].normalize()==e.signal_date)
            reason = 'warmup' if e.signal_date.year<2015 else ('occupied_or_closed_day' if blocked else 'selected')
            selected = reason=='selected'
            decisions.append((ticker,e.source_id,e.bar,e.signal_time,'source',selected,reason))
            if not selected:
                continue
            status,entry = settle(frame,time,e,horizon)
            orders.append((ticker,e.source_id,e.bar,status,entry))
            if status!='filled':
                continue
            cap = deadline(time[entry],strategy)
            end = time.searchsorted(cap)
            position[entry:end] = 1.
            last_sale = end
            for i,new_x,why in ((entry,1.,'entry'),(end,0.,'cap')):
                if i<len(time):
                    ledger.append((ticker,i,time[i],1.-new_x,new_x,2*new_x-1.,.0005,
                                   float(frame.open.iat[i]),e.source_id,why,cap))
    tables['ledger'] = pd.DataFrame(ledger,columns=LEDGER)
    tables['decisions'] = pd.DataFrame(decisions,columns=DECISIONS).astype({'selected':bool})
    tables['orders'] = pd.DataFrame(orders,columns=ORDERS)
    return positions
