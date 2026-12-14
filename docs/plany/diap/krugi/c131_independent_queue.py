"""Chronological decision queue. No lookup of fills before submission."""
import numpy as np
import pandas as pd
from c110_independent_clock import next_weekday
from c114_independent_pipeline import DECISIONS,LEDGER
from c114_independent_source import require
from c116_independent_execution import ORDERS,execute as reference
from c131_independent_day import permit,STEP,HOUR

FLAGS = 'ticker source_id route g free occupied sold spent active'.split()
EDGES = 'ticker source_id own_status legacy_status exit_status'.split()


def unavailable(limit,end):
    return 'expired' if limit>=end else 'pending'


def maturity(limit,cap):
    return 'pending' if limit>=cap else 'mark'


def flag(event,route,g,occupied,sold,spent,active):
    available = not (occupied or sold or spent or active)
    reason = ('warmup' if event.signal_time.year<2015 else 'filter' if not g else
              'occupied_or_closed_day' if occupied or sold else 'spent' if not available else 'selected')
    return (event.ticker,event.source_id,route,g,available,occupied,sold,spent,active),reason


def ref_trace(events,orders,ledger,ends,horizon):
    flags,edges = [],[]
    issued = {o.source_id:o for o in orders.itertuples()}
    by_source = {}
    for r in ledger.itertuples():
        by_source.setdefault(r.source_id,{})[r.reason] = r
    last = {}
    for e in events.itertuples():
        t,key = e.ticker,e.source_id
        exit_time = last.get(t)
        occupied = t in last and (exit_time is None or exit_time>=e.signal_time)
        sold = not occupied and exit_time is not None and exit_time.normalize()==e.signal_date
        f,reason = flag(e,'NIGHT',True,occupied,sold,False,False)
        flags.append(f)
        require((reason=='selected')==(key in issued),'REF temporal linkage')
        if key not in issued:
            continue
        order = issued[key]
        actual = order.status
        own = actual
        terminal = 'none'
        if actual in ('pending','expired'):
            end = e.signal_date+19*HOUR
            own = unavailable(ends[t],end)
            require(actual==unavailable(horizon,end),'REF expiry')
        elif actual=='filled':
            trace = by_source[key]
            if 'cap' in trace:
                last[t] = trace['cap'].timestamp
                terminal = 'filled'
            else:
                last[t] = None
                terminal = maturity(ends[t],trace['entry'].cap)
        edges.append([t,key,own,actual,terminal])
    return pd.DataFrame(flags,columns=FLAGS),pd.DataFrame(edges,columns=EDGES)


def replay(t,b,events,name,signs,own,horizon,rows):
    positions = np.zeros(len(b))
    times = pd.DatetimeIndex(b.vremya)
    position = pending = sold = spent = None
    cursor = 0
    # Consume only opens strictly before the next decision. Once a submission
    # reaches an open it is cleared, including a dividend cancellation.
    for event in [*events.itertuples(),None]:
        boundary = len(b) if event is None else int(times.searchsorted(event.signal_time))
        while cursor<boundary and (position is not None or pending is not None):
            now = times[cursor]
            if position is not None:
                key,cap,edge = position
                if now>=cap:
                    sold = now.normalize()
                    rows['ledger'].append((t,cursor,now,1.,0.,-1.,.0005,float(b.open.iat[cursor]),key,'cap',cap))
                    edge[-1] = 'filled'
                    position = None
            if pending is not None:
                key,start,end,cap,order,edge = pending
                if now>=end:
                    order[3] = edge[2] = edge[3] = 'expired'
                    pending = None
                elif now>=start:
                    status = 'div' if b.zapret_div.iat[cursor] else 'filled'
                    order[3] = edge[2] = edge[3] = status
                    order[4] = cursor
                    pending = None
                    if status=='filled':
                        position = (key,cap,edge)
                        rows['ledger'].append((t,cursor,now,0.,1.,1.,.0005,float(b.open.iat[cursor]),key,'entry',cap))
            positions[cursor] = float(position is not None)
            cursor += 1
        cursor = boundary
        if event is None:
            break
        at,day,key = event.signal_time,event.signal_date,event.source_id
        if pending is not None and at>=pending[2]:
            _,_,end,_,order,edge = pending
            order[3] = edge[2] = unavailable(own,end)
            edge[3] = unavailable(horizon,end)
            pending = None
        daily = event.reason=='day'
        g = permit(name,signs[t,at]) if daily else True
        f,reason = flag(event,'DAY' if daily else 'NIGHT',g,position is not None,
                        sold==day,spent==day,pending is not None)
        rows['flags'].append(f)
        select = reason=='selected'
        rows['decisions'].append((t,key,event.bar,at,'source',select,reason))
        if not select:
            continue
        spent = day
        start = at if daily else day+pd.Timedelta(minutes=1100)
        end = at+STEP if daily else day+19*HOUR
        cap = min(at+HOUR if daily else next_weekday(day,minute=610),next_weekday(day,6))
        order = [t,key,event.bar,'pending',-1]
        edge = [t,key,'pending','pending','none']
        rows['orders'].append(order)
        rows['edges'].append(edge)
        pending = (key,start,end,cap,order,edge)
    if pending is not None:
        _,_,end,_,order,edge = pending
        order[3] = edge[2] = unavailable(own,end)
        edge[3] = unavailable(horizon,end)
    if position is not None:
        _,cap,edge = position
        edge[-1] = maturity(own,cap)
    return positions


def execute(cache,source,name,horizon):
    ends = {t:horizon if cache.error else b.vremya.iat[-1]+STEP for t,b in cache.raw.items()}
    events = source['events']
    if name=='C131:REF118-S6':
        x,d,l,o = reference(cache,source,horizon)
        flags,edges = ref_trace(events,o,l,ends,horizon)
        return x,dict(decisions=d,ledger=l,orders=o,flags=flags,edges=edges)
    columns = dict(decisions=DECISIONS,orders=ORDERS,ledger=LEDGER,flags=FLAGS,edges=EDGES)
    rows = {k:[] for k in columns}
    signs = {(r.ticker,r.at):r.b_mask for r in source['day_hours'].itertuples() if r.anchor}
    positions = {}
    for t,b in sorted(cache.raw.items()):
        if cache.error:
            b = b.loc[b.vremya<cache.error[0]]
        positions[t] = replay(t,b,events.loc[events.ticker==t],name,signs,ends[t],horizon,rows)
    return positions,{k:pd.DataFrame(rows[k],columns=cols) for k,cols in columns.items()}
