"""Link recorded decisions to raw witnesses and filled positions without running a strategy."""
from itertools import combinations
import json
import math
import pandas as pd
from c118_saved_policy import audit_votes,verify_policy as ref_check,fill_links,require
from c110_spec import deadline,SOURCE_FIELDS
from c110_saved_source import NATIVE
from c116_orders import DECISIONS,ORDERS,LEDGER
from c118_sides import CROSSES,EVENING
from c114_votes import EVENTS
from c128_spec import PAIRS,strategy_for
from c128_observe import previous,AUDIT,PRIOR,SharedLoss,detail,observe,STEP


def rows(frame,cols,want,label):
    require(list(frame)==cols and sorted(frame.itertuples(index=False,name=None))==sorted(want),label)


def witnesses(tables,raw,name,s,horizon):
    events = tables['events']
    day = events.reason=='day'
    audit_votes(dict(tables,events=events.loc[~day]),raw,'C118:'+s+'-1')
    ctx = {}
    for ticker,b in raw.items():
        n = tables['source_native']
        n = n.loc[n.ticker==ticker].reset_index(drop=True).copy()
        for k in ('close','volume'):
            n[k] = b[k].to_numpy()[n.bar]
        c = tables['source_common']
        ctx[ticker] = dict(standard=n,days=c[c.ticker==ticker].set_index('den'))
    if s=='S5':
        require(not day.any(),'unexpected day signal')
        return ctx,[]
    audit,expected = observe(ctx,name,0,horizon)
    rows(events.loc[day],EVENTS,expected.itertuples(index=False,name=None),'day signals')
    return ctx,audit


def recorded(raw,ledger,ctx):
    fills,exits,targets = {},{},{}
    for t,b in raw.items():
        subset = ledger[ledger.ticker==t].copy()
        # fill_links validates C118 economics. Original exit reasons are validated in link().
        converted = subset.copy()
        converted.loc[converted.reason=='vwap','reason'] = 'cap'
        fill_links(b,converted)
        fills[t] = {r.bar:r for r in subset.itertuples()}
        exits[t] = {r.timestamp.normalize():r.bar for r in fills[t].values() if not r.x}
        n = ctx[t]['standard']
        targets[t] = pd.DatetimeIndex(n.vremya[n.close>=n.Wstd])+STEP
    require(sum(map(len,fills.values()))==len(ledger),'ledger keys')
    return fills,exits,targets


def link(e,order,b,grid,horizon,targets,fills):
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
    if intraday:
        j = targets.searchsorted(grid[i]+STEP)
        if j<len(targets):
            at = min(cap,targets[j])
    for h,v in [(i,1),(grid.searchsorted(at),0)]:
        if h>=len(grid):
            continue
        reason = 'entry' if v else 'cap' if grid[h]>=cap else 'vwap'
        r = fills.pop(h,None)
        require(r is not None and (r.source_id,r.x,r.reason,r.cap)==(e.source_id,v,reason,cap),'fill ownership')


def exclusions(name,free,raw,ledger,prior,audit):
    denied = {}
    if name in PAIRS:
        history = SharedLoss(prior['S5'])
        for d,active in free.items():
            for a,b in combinations(sorted(active),2):
                win,text = history.edge(a,b,d,name)
                audit.append((a,active[a].bar,'pair',text))
                if win:
                    denied[active[b if win==a else a].source_id] = 'conflict'
    elif strategy_for(name)=='S5':
        last = {}
        trades = {}
        for r in ledger.itertuples():
            if r.x:
                last[r.ticker] = r.bar
            else:
                trades.setdefault(r.ticker,[]).append((last[r.ticker],r.bar))
        pointers = {}
        for d in sorted(free):
            for t,e in free[d].items():
                k = pointers.get(t,0)
                closed = trades.get(t,[])
                sale = -1
                b = raw[t]
                if k<len(closed) and closed[k][1]<=e.bar:
                    i,j = closed[k]
                    pointers[t] = k+1
                    p = float(b.open.iat[i])
                    loss = math.log(float(b.open.iat[j])/p)+.87*math.fsum(b['div'].iloc[i+1:j+1])-.001
                    if loss<0:
                        sale = int(j)
                        if name=='C128:LOSS-S5' or b.close.iat[e.bar]<p:
                            denied[e.source_id] = 'loss'
                audit.append((t,e.bar,'memory',detail(sale=sale)))
    return denied


def verify_policy(tables,meta,raw,name,view_name='primary',prior=None):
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
    if prior is None:
        prior = {}
    require(name not in PAIRS or 'S5' in prior,'prior missing')
    require(meta['policy_id']==name and type(meta['offset'])==int and meta['offset']==0 and
            view_name=='primary','metadata')
    s = strategy_for(name)
    require(('prior' in tables)==(name=='C128:REF118-S5'),'prior inventory')
    if name.startswith('C128:REF118-'):
        require('audit' not in tables,'foreign audit')
        key = 'C118:'+s+'-1'
        ref_check(tables,dict(meta,policy_id=key),raw,key)
        if s=='S5':
            expected = previous(tables)
            rows(tables['prior'],PRIOR,expected.itertuples(index=False,name=None),'prior values')
            prior[s] = expected
        return
    horizon = max(b.vremya.max() for b in raw.values())+STEP
    ctx,audit = witnesses(tables,raw,name,s,horizon)
    grid = {t:pd.DatetimeIndex(b.vremya) for t,b in raw.items()}
    origins = {(t,json.loads(v)['last']):i for t,i,_,v in audit}
    events,decisions,orders,ledger = (tables[k] for k in ('events','decisions','orders','ledger'))
    fills,exits,targets = recorded(raw,ledger,ctx)
    reasons,intents = [{r.source_id:r for r in frame.itertuples()} for frame in (decisions,orders)]
    require(events.source_id.is_unique and len(events)==len(decisions)==len(reasons)
            and len(orders)==len(intents) and decisions.selected.dtype.kind=='b','inventory')
    free,why = {},{}
    for e in events.itertuples():
        t,d = e.ticker,e.signal_date
        start = origins[t,e.bar] if e.reason=='day' else e.bar
        if d.year<2015:
            why[e.source_id] = 'warmup'
        elif (raw[t].position.iat[start] or raw[t].position.iat[e.bar]
              or exits[t].get(d,len(grid[t]))<=e.bar):
            why[e.source_id] = 'occupied_or_closed_day'
        elif s=='S5':
            free.setdefault(d,{})[t] = e
    why.update(exclusions(name,free,raw,ledger,prior,audit))
    rows(tables['audit'],AUDIT,audit,'decision witnesses')
    for e in events.itertuples():
        t,k = e.ticker,e.source_id
        require(k in reasons,'decision missing')
        r = reasons[k]
        require((r.ticker,r.bar,r.decision_time,r.action,r.reason,r.selected)==
                (t,e.bar,e.signal_time,'source',why.get(k,'selected'),k not in why),'decision')
        if r.selected:
            require(k in intents,'order missing')
            link(e,intents.pop(k),raw[t],grid[t],horizon,targets[t],fills[t])
    require(not intents and not any(fills.values()),'orphan fills or orders')
