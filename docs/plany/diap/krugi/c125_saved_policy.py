"""Check complete archived C125 source points, admission witnesses and fills."""
import pandas as pd
from c118_saved_policy import audit_votes, fill_links, link_order
from c116_saved_policy import windows
from c125_spec import strategy_for
from c125_events import Tape, family, observation, level, SLOT, CLOSE, EVENTS, EVENING


def require(ok,label):
    if not ok:
        raise ValueError('Saved C125 '+label)


def check_observations(tables,raw,name):
    s = strategy_for(name)
    windows(tables,raw,s)
    kind,diag = family(name)
    common = tables['source_common'].set_index(['ticker','den'])
    tapes = {}
    for ticker,frame in tables['source_native'].groupby('ticker'):
        n = frame.reset_index(drop=True).copy()
        for key in ('open','close','volume','high','low'):
            n[key] = raw[ticker][key].to_numpy()[n.bar]
        tapes[ticker] = Tape(n,common.loc[ticker])
    daily = tables['evening']
    require(list(daily)==EVENING and list(tables['events'])==EVENTS,'source schema')
    require(daily.admitted.dtype.kind=='b' and daily.end_bar.dtype.kind in 'iu','source types')
    require(not daily.duplicated(['ticker','day']).any(),'duplicate witness')
    require(len(daily)==sum(len(b.days) for b in tapes.values()),'missing day')
    expected = []
    for r in daily.itertuples():
        b,d = tapes[r.ticker],r.day
        require(d in b.slots,'unknown day')
        end = b.slots[d].get(1060)
        why,witness = observation(tapes,r.ticker,d,s,kind,0,diag)
        require((r.reason,r.stats,r.admitted,r.end_bar)==
                (why,witness,why=='accepted',end.bar if end else -1),'admission')
        if r.admitted:
            sid = f'C125|{s}|{r.ticker}|{(d+CLOSE).isoformat()}|{name}|0'
            expected.append((r.ticker,sid,s,r.end_bar,d+SLOT,d+CLOSE,d,True,b.quality[d][1],level(end,s),'ready'))
    require(sorted(tables['events'].itertuples(index=False,name=None))==sorted(expected),'source links')


def verify_policy(tables,meta,raw,name,view_name='primary'):
    require(meta['policy_id']==name and type(meta['offset'])==int and meta['offset']==0 and
            view_name=='primary','metadata')
    if name.startswith('C125:REF118-'):
        audit_votes(tables,raw,'C118:'+strategy_for(name)+'-1')
    else:
        check_observations(tables,raw,name)
    events,decisions,orders,ledger = (tables[k] for k in ('events','decisions','orders','ledger'))
    reasons = {r.source_id:r for r in decisions.itertuples()}
    intents = {r.source_id:r for r in orders.itertuples()}
    require(len(reasons)==len(decisions)==len(events) and set(ledger.ticker)<=set(raw),'inventory')
    require(len(intents)==len(orders) and decisions.selected.dtype.kind=='b','order ID/type')
    horizon = max(b.vremya.max() for b in raw.values())+pd.Timedelta(minutes=10)
    for t,b in raw.items():
        fills = fill_links(b,ledger[ledger.ticker==t])
        time,linked = pd.DatetimeIndex(b.vremya),set()
        exits = {r.timestamp.normalize():r.bar for r in fills.values() if not r.x}
        for e in events[events.ticker==t].itertuples():
            r = reasons[e.source_id]
            free = b.position.iat[e.bar]==0 and exits.get(e.signal_date,len(time))>e.bar
            why = 'warmup' if e.signal_date.year<2015 else ('selected' if free else 'occupied_or_closed_day')
            require((r.ticker,r.bar,r.decision_time,r.action,r.reason,r.selected)==
                    (t,e.bar,e.signal_time,'source',why,why=='selected'),'decision')
            if r.selected:
                require(e.source_id in intents,'order missing')
                link_order(intents.pop(e.source_id),e,time,b,horizon,fills,linked)
        require(linked==set(fills),'unlinked ledger')
    require(not intents,'foreign order')
