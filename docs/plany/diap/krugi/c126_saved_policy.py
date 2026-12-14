"""Check complete archived C126 source points, admission witnesses and fills."""
import pandas as pd
from c118_saved_policy import audit_votes, fill_links, link_order
from c116_saved_policy import windows
from c126_spec import strategy_for
from c126_events import Tape, row, EVENTS, EVENING
from c118_saved_policy import check_stream
from c118_sides import CROSSES


def require(ok,label):
    if not ok:
        raise ValueError('Saved C126 '+label)


def check_observations(tables,raw,name):
    s = strategy_for(name)
    windows(tables,raw,s)
    common = {(r.ticker,r.den):(r.A20,r.Q0) for r in tables['source_common'].itertuples()}
    tapes,crosses = {},[]
    stream = tables['crossings']
    require(list(stream)==CROSSES,'crossing schema')
    for ticker,frame in tables['source_native'].groupby('ticker'):
        n = frame.reset_index(drop=True).copy()
        check_stream(ticker,raw[ticker],n,s,common,crosses)
        for key in ('close','volume'):
            n[key] = raw[ticker][key].to_numpy()[n.bar]
        quality = {
            d:common[ticker,d] for d in n.den.drop_duplicates()}
        tapes[ticker] = Tape(n,stream[stream.ticker==ticker],quality)
    compare(stream,crosses)
    expected,events = [],[]
    for ticker,tape in tapes.items():
        for i in range(len(tape.days)):
            record,event = row(tapes,ticker,i,name,0)
            expected.append(record)
            if event:
                events.append(event)
    require(list(tables['evening'])==EVENING and list(tables['events'])==EVENTS,'schema')
    compare(tables['evening'],expected)
    compare(tables['events'],events)


def compare(frame,rows):
    require(sorted(frame.itertuples(index=False,name=None))==sorted(rows),'inconsistent witness')
    for key in ('ready','volume_ok','qualified','admitted','admission_ready'):
        if key in frame and len(frame):
            require(frame[key].dtype.kind=='b',key)


def verify_policy(tables,meta,raw,name,view_name='primary'):
    require(meta['policy_id']==name and type(meta['offset'])==int and meta['offset']==0 and
            view_name=='primary','metadata')
    if name.startswith('C126:REF118-'):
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
