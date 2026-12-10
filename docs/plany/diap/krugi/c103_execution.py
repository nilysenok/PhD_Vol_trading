"""C103 next-existing-open positions; event generation never sees fill price."""
import numpy as np
import pandas as pd
from c103_inputs import normalize


def entry_allowed(b,event,i):
    signal = int(event['signal_bar'])
    if not event['eligible'] or i!=signal+1 or i>=len(b):
        return False
    row = b.iloc[i]
    signal_row = b.iloc[signal]
    if row.den<pd.Timestamp('2015-01-01'):
        return False
    if row.den.weekday()>=5 or row.den!=signal_row.den or not 660<=signal_row.minute<=1070:
        return False
    if bool(row.get('zapret_div',False)):
        return False
    if event['hourly']:
        return row.vremya==event['expected_entry']
    return row.vremya<event['cap']


def change(ledger,b,i,x,old,campaign,reason,signal,cap):
    ledger.append(dict(bar=i,timestamp=b.vremya.iloc[i],signal_bar=signal,
        old_x=old,x=x,delta_x=x-old,fee=.0005*abs(x-old),campaign=campaign,
        reason=reason,cap=cap))


def simulate(raw,events,name=None):
    b = normalize(raw)
    table = events['events'] if isinstance(events,dict) else events
    lookup = {} if table.empty else table.set_index('signal_bar').to_dict('index')
    positions,ledger,campaigns = np.zeros(len(b)),[],[]
    pending,current = None,None
    x,campaign,closed_day = 0.,0,None
    for i,row in b.iterrows():
        if x>0 and row.vremya>=current['cap']:
            change(ledger,b,i,0.,x,campaign,'timer',-1,current['cap'])
            x,closed_day,pending = 0.,row.den,None
        elif pending is not None:
            target,signal,reason,item = pending
            if target==0 and x>0:
                change(ledger,b,i,0.,x,campaign,reason,signal,current['cap'])
                x,closed_day = 0.,row.den
            elif x==0 and closed_day!=row.den and entry_allowed(b,item,i):
                current = item
                campaign += 1
                x = 1.
                change(ledger,b,i,x,0.,campaign,'entry',signal,current['cap'])
                campaigns.append(dict(campaign=campaign,entry_bar=i,entry=row.vremya,
                    signal_bar=signal,cap=current['cap'],target=current['target'],lower=current['lower']))
        pending = None
        positions[i] = x
        if x>0 and not current['hourly']:
            hit = row.vplus>0 and (row.close>=current['target'] or row.close<=current['lower'])
            six = current['six_close'] and i-int(current['signal_bar'])>=6
            if hit or six:
                pending = (0.,i,'barrier' if hit else 'six_close',None)
        item = lookup.get(i)
        if item is not None and x==0 and closed_day!=row.den:
            item['signal_bar'] = i
            pending = (1.,i,'entry',item)
    return dict(position=positions,ledger=pd.DataFrame(ledger),campaigns=campaigns)
