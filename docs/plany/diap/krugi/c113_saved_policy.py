"""Audit stored decisions and links to the recorded fills, without execution."""
import numpy as np
import pandas as pd
from c110_spec import deadline
from c113_models import score
from c113_saved_bg import require, bits, verify_examples


def prediction(event, strategy, models, mechanism, used, cache):
    at = pd.Timestamp(event.signal_time)
    if at.year < 2015 or not event.admission_ready:
        return '', '', '', '', False
    cutoff = pd.Timestamp(year=at.year,month=1,day=1).isoformat()
    used.add(cutoff)
    if models[cutoff]['status']=='COLD' and at.month>=7:
        cutoff = pd.Timestamp(year=at.year,month=7,day=1).isoformat()
        used.add(cutoff)
    c = bits(strategy,event.signal_start,event.x0,event.x1)
    if (cutoff,c) not in cache:
        cache[cutoff,c] = score(models[cutoff],tuple(map(int,c)),mechanism)
    m,r,allowed = cache[cutoff,c]
    return c,cutoff,str(m) if m is not None else '',str(r) if r is not None else '',allowed


def fill_links(frame, rows):
    x = frame.position.to_numpy(float)
    require(np.isin(x,[0.,1.]).all() and (x[frame.vremya.dt.year<2015]==0).all(),'position')
    old = np.r_[0.,x[:-1]]
    changes = np.flatnonzero(x!=old)
    require(rows.bar.tolist()==changes.tolist(),'ledger coverage')
    for r in rows.itertuples():
        i = r.bar
        require(isinstance(i,(int,np.integer)) and type(i)!=bool and frame.vremya.iat[i]==r.timestamp,'execution bar')
        require((r.old_x,r.x,r.delta_x,r.fee,r.price)==(old[i],x[i],x[i]-old[i],.0005,frame.open.iat[i]),
                'ledger cash')
        require(r.reason==('entry' if r.x else 'cap'),'execution reason')
    return {r.bar:r for r in rows.itertuples()}


def link_intent(event, frame, times, fills, linked, strategy):
    i = int(event.bar)+1
    if i>=len(times) or times[i].normalize()!=event.signal_date or times[i].hour>=18 or frame.zapret_div.iat[i]:
        return
    cap = deadline(times[i],strategy)
    j = times.searchsorted(cap)
    for k,target in ((i,1),(j,0)):
        if k==len(times):
            continue
        require(k in fills and k not in linked,'missing or reused fill')
        row = fills[k]
        require(row.x==target and row.source_id==event.source_id and row.cap==cap,'fill owner')
        linked.add(k)


def verify_policy(tables, meta, raw, name):
    strategy = name[5:7]
    require(meta['owner']=='C113:'+strategy+'-1' and meta['policy_id']==name,'owner')
    models = verify_examples(tables,meta,raw,strategy)
    used,cache = set(),{}
    decisions = tables['predictions']
    candidates = tables['events']
    require(not decisions.source_id.duplicated().any() and len(decisions)==len(candidates),'decision inventory')
    saved = {r.source_id:r for r in decisions.itertuples()}
    ledger = tables['ledger']
    require(set(ledger.ticker).issubset(raw),'foreign ledger')
    for ticker,frame in raw.items():
        times = pd.DatetimeIndex(frame.vremya)
        rows = ledger[ledger.ticker==ticker]
        fills = fill_links(frame,rows)
        exited = {k.timestamp.normalize():k.bar for k in fills.values() if not k.x}
        linked = set()
        for event in candidates[candidates.ticker==ticker].itertuples():
            r = saved[event.source_id]
            require((r.ticker,r.bar,r.at)==(ticker,event.bar,event.signal_time.isoformat()),'source link')
            expected = prediction(event,strategy,models,int(name[-1]),used,cache)
            require(type(r.admitted) is bool and type(r.intent) is bool,'typed decisions')
            require((r.c,r.cutoff,r.mean,r.ratio,r.admitted)==expected,'stored prediction')
            free = frame.position.iat[event.bar]==0 and exited.get(event.signal_date,len(frame))>event.bar
            require(r.intent==bool(r.admitted and free),'execution intent')
            if r.intent:
                link_intent(event,frame,times,fills,linked,strategy)
        require(linked==set(fills),'unlinked ledger')
    require(used==set(models),'missing or extra requests')
