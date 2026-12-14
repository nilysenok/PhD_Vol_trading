"""Link recorded decisions to raw witnesses and filled positions without running a strategy."""
import pandas as pd
from c118_saved_policy import audit_votes,verify_policy as ref_check,fill_links,require
from c110_spec import deadline,SOURCE_FIELDS
from c110_saved_source import NATIVE
from c116_orders import DECISIONS,ORDERS,LEDGER
from c118_sides import CROSSES,EVENING
from c114_votes import EVENTS
from c130_spec import strategy_for
from c130_observe import AUDIT,observe,STEP


def rows(frame,cols,want,label):
    require(list(frame)==cols and sorted(frame.itertuples(index=False,name=None))==sorted(want),label)


def witnesses(tables,raw,name,s,horizon):
    events = tables['events']
    day = events.reason.isin(['day','pivot'])
    if s=='S6':
        audit_votes(dict(tables,events=events.loc[~day]),raw,'C118:S6-1')
    else:
        require(day.all() and tables['crossings'].empty and tables['evening'].empty,'foreign source')
    ctx = {}
    for ticker,b in raw.items():
        n = tables['source_native']
        n = n.loc[n.ticker==ticker].reset_index(drop=True).copy()
        for k in ('open','high','low','close','volume'):
            n[k] = b[k].to_numpy()[n.bar]
        c = tables['source_common']
        ctx[ticker] = dict(standard=n,days=c[c.ticker==ticker].set_index('den'))
    audit,expected = observe(ctx,name,0,horizon)
    rows(events.loc[day],EVENTS,expected.itertuples(index=False,name=None),'day signals')
    return ctx,audit


def recorded(raw,ledger,ctx):
    fills,exits = {},{}
    for t,b in raw.items():
        subset = ledger[ledger.ticker==t].copy()
        fill_links(b,subset)
        fills[t] = {r.bar:r for r in subset.itertuples()}
        exits[t] = {r.timestamp.normalize():r.bar for r in fills[t].values() if not r.x}
    require(sum(map(len,fills.values()))==len(ledger),'ledger keys')
    return fills,exits


def link(e,order,b,grid,horizon,fills):
    t,d = e.ticker,e.signal_date
    intraday = e.reason=='day'
    first = e.signal_time if intraday else d+pd.Timedelta(minutes=1100)
    end = d+pd.Timedelta(minutes=1070 if intraday else 1140)
    i = grid.searchsorted(first)
    if i>=len(grid) or grid[i]>=end:
        status = 'pending' if horizon<end else 'expired'
        i = -1
    else:
        status = 'div' if b.zapret_div.iat[i] else 'filled'
    require((order.ticker,order.bar,order.status,order.open_bar)==(t,e.bar,status,i),'order')
    if status!='filled':
        return
    cap = d+pd.Timedelta(hours=18) if intraday else deadline(grid[i],e.strategy)
    at = cap
    for h,v in [(i,1),(grid.searchsorted(at),0)]:
        if h>=len(grid):
            continue
        reason = 'entry' if v else 'cap'
        r = fills.pop(h,None)
        require(r is not None and (r.source_id,r.x,r.reason,r.cap)==(e.source_id,v,reason,cap),'fill ownership')


def verify_policy(tables,meta,raw,name,view_name='primary'):
    for key,fields in [('events',EVENTS),('ledger',LEDGER),('decisions',DECISIONS),
                       ('orders',ORDERS),('crossings',CROSSES),('evening',EVENING)]:
        require(list(tables[key])==list(fields),key+' schema')
    base = set(SOURCE_FIELDS)|{'den','ticker','bar','i_dnya','i_setki'}
    derived = {'vplus','minute','decision_time','typical'}
    extra = {'A20','Q0','P','native_history','std_volume'}
    for key,core,options in [('source_native',base|set(NATIVE)|derived,extra),
                             ('positions',base|{'position'},derived)]:
        columns = tables[key].columns
        require(columns.is_unique and set(columns) in (core,core|options),key+' schema')
    require(meta['policy_id']==name and type(meta['offset'])==int and meta['offset']==0 and
            view_name=='primary','metadata')
    s = strategy_for(name)
    require('prior' not in tables,'foreign prior')
    if name.startswith('C130:REF118-'):
        require('audit' not in tables,'foreign audit')
        key = 'C118:'+s+'-1'
        ref_check(tables,dict(meta,policy_id=key),raw,key)
        return
    horizon = max(b.vremya.max() for b in raw.values())+STEP
    ctx,audit = witnesses(tables,raw,name,s,horizon)
    grid = {t:pd.DatetimeIndex(b.vremya) for t,b in raw.items()}
    events,decisions,orders,ledger = (tables[k] for k in ('events','decisions','orders','ledger'))
    fills,exits = recorded(raw,ledger,ctx)
    reasons,intents = [{r.source_id:r for r in frame.itertuples()} for frame in (decisions,orders)]
    require(events.source_id.is_unique and len(events)==len(decisions)==len(reasons)
            and len(orders)==len(intents) and decisions.selected.dtype.kind=='b','inventory')
    why = {}
    for e in events.itertuples():
        t,d = e.ticker,e.signal_date
        if d.year<2015:
            why[e.source_id] = 'warmup'
        elif (raw[t].position.iat[e.bar]
              or exits[t].get(d,len(grid[t]))<=e.bar):
            why[e.source_id] = 'occupied_or_closed_day'
    rows(tables['audit'],AUDIT,audit,'decision witnesses')
    for e in events.itertuples():
        t,k = e.ticker,e.source_id
        require(k in reasons,'decision missing')
        r = reasons[k]
        require((r.ticker,r.bar,r.decision_time,r.action,r.reason,r.selected)==
                (t,e.bar,e.signal_time,'source',why.get(k,'selected'),k not in why),'decision')
        if r.selected:
            require(k in intents,'order missing')
            link(e,intents.pop(k),raw[t],grid[t],horizon,fills[t])
    require(not intents and not any(fills.values()),'orphan fills or orders')
