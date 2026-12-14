"""C114 saved native inputs and witness checks. No generator or callback."""
import numpy as np
import pandas as pd
from c104_provenance import selected_digest
from c110_spec import SOURCE_FIELDS
from c110_saved_source import native_raw_columns, common_columns, equal_frame, NATIVE
from c113_saved_policy import fill_links, link_intent


def require(condition, label):
    if not condition:
        raise ValueError('C114 saved '+label)


def verify_source(tables, metadata, strategy):
    required = {'positions', 'source_native', 'source_common', 'events'}
    if not required.issubset(tables):
        raise ValueError('Missing saved source feature evidence')
    positions = tables['positions']
    tickers = sorted(positions.ticker.unique())
    if len(tickers) != 17:
        raise ValueError('Candidate source evidence must contain all17tickers')
    for key in ('source_native', 'source_common', 'events'):
        if not set(tables[key].ticker).issubset(tickers):
            raise ValueError('Unknown ticker in saved source evidence: '+key)
    raw_by_ticker = {t: part.reset_index(drop=True) for t, part in positions.groupby('ticker', sort=True)}
    digest = selected_digest({t: raw[[x for x in SOURCE_FIELDS if x in raw]]
                              for t, raw in raw_by_ticker.items()})
    if digest != metadata['source_digest']:
        raise ValueError('Saved raw source digest differs from callback input')
    for ticker, raw in raw_by_ticker.items():
        if raw.bar.dtype.kind not in 'iu' or raw.bar.tolist() != list(range(len(raw))) or raw.vremya.duplicated().any():
            raise ValueError('Saved raw bar index incomplete/duplicated')
        native, days, tr = native_raw_columns(raw)
        equal_frame(tables['source_native'].loc[tables['source_native'].ticker == ticker],
                    native, NATIVE, 'native-source replay '+ticker)
        common = common_columns(raw, days, tr)
        equal_frame(tables['source_common'].loc[tables['source_common'].ticker == ticker],
                    common, list(common.columns), 'common-source replay '+ticker)
    return raw_by_ticker


def check_rows(tables, raw, strategy):
    rows = tables['triples']
    require(set(rows.ticker)<=set(raw),'foreign vote')
    if len(rows):
        for key in ('bar','i0','i1','a','b','peers','n','sa','sb'):
            require(rows[key].dtype.kind in 'iu' and not rows[key].isna().any(),'integer '+key)
        for key in ('complete','ready','level','hit','first'):
            require(rows[key].dtype.kind=='b' and not rows[key].isna().any(),'predicate '+key)
    parts = []
    for k,(ticker,b) in enumerate(raw.items()):
        hi,lo = b.high,b.low
        require(((hi>=b.open)&(hi>=b.close)&(lo<=b.open)&(lo<=b.close)&(lo>0)
                 &(b.volume>=0)).all() and np.isfinite(b[['open','close','high','low','volume']]).all().all(),
                'raw integrity')
        native = tables['source_native']
        f = native[native.ticker==ticker].set_index('bar')
        time = pd.DatetimeIndex(f.vremya)
        minute = time.hour*60+time.minute
        window = (minute>=660)&(minute<(1070 if strategy=='S5' else 1020))&(time==time.round('10min'))
        f = f[window]
        x = rows[rows.ticker==ticker].reset_index(drop=True).copy()
        require(x.bar.tolist()==f.index.tolist(),'full window')
        if x.empty:
            continue
        x['stamp'] = f.vremya.to_numpy()
        grid = pd.DatetimeIndex(b.vremya)
        closes,valid = [],np.ones(len(x),bool)
        for key,d in [('i0',60),('i1',30),('bar',0)]:
            j = grid.get_indexer(x.stamp-pd.Timedelta(minutes=d))
            require(x[key].tolist()==j.tolist(),'calendar '+key)
            valid &= (j>=0)&(b.volume.to_numpy()[j]>0)
            closes.append(b.close.to_numpy()[j])
        require(np.array_equal(valid,x.complete),'volume mask')
        for field,diff in zip(('a','b'),np.diff(np.stack(closes),axis=0)):
            require(np.array_equal(np.sign(diff)*valid,x[field]),'sign '+field)
        daily = tables['source_common']
        day = daily[daily.ticker==ticker].set_index('den').reindex(f.den)
        ready = f.source_ready.to_numpy(bool)&(day.A20.to_numpy()>0)&(day.Q0.to_numpy()>0)
        limit = (f.R3 if strategy=='S5' else f.Wstd+0.6*f.A14).to_numpy(float)
        level = closes[2]>limit if strategy=='S5' else closes[2]>=limit
        require(np.array_equal(ready,x.ready) and np.array_equal(ready&level,x.level),'own level')
        x['Q0'],x['L_star'] = day.Q0.to_numpy(),limit
        x['member'] = valid*(1<<k)
        parts.append(x)
    return pd.concat(parts,ignore_index=True) if parts else None


def audit_votes(x, events, name):
    if x is None:
        require(events.empty,'events outside window')
        return
    idx, _ = pd.factorize(x.stamp)
    for own,other in [('member','peers'),('complete','n'),('a','sa'),('b','sb')]:
        total = np.bincount(idx,weights=x[own])
        require(np.array_equal(x[other]+x[own].astype(int),total[idx]),'peer total '+other)
    first,second = np.sign(x.sa),np.sign(x.sb)
    pattern = {'1':(x.a==1)&(first!=1)&(second==1),
               '2':(x.a!=1)&(first==1)&(second==1),
               '3':(x.a==1)&(first==1)&(second==-1)}[name[-1]]
    hit = (x.b==1)&pattern&x.level&(x.n>=8)
    require(np.array_equal(x.hit,hit),'event eligibility')
    quota = x.assign(day=x.stamp.dt.normalize()).loc[hit].drop_duplicates(['ticker','day'])
    require(np.array_equal(x['first'],x.index.isin(quota.index)),'quota')
    require(len(events)==len(quota) and not events.source_id.duplicated().any(),'event count')
    by_id = events.set_index('source_id')
    for r in quota.itertuples():
        t = r.stamp+pd.Timedelta(minutes=10)
        sid = f'C114|{name[5:7]}|{r.ticker}|{t.isoformat()}|{name}|30'
        require(sid in by_id.index,'event ID')
        e = by_id.loc[sid]
        require((e.ticker,e.bar,e.signal_start,e.signal_time,e.signal_date,e.strategy,e.reason)==
                (r.ticker,r.bar,r.stamp,t,r.day,name[5:7],'ready') and isinstance(e.admission_ready,(bool,np.bool_)) and e.admission_ready
                and (r.Q0,r.L_star)==(e.Q0,e.L_star),'event link')


def verify_policy(tables, meta, raw, name):
    strategy = name[5:7]
    require(meta['policy_id']==name and meta['h']==30,'policy')
    events,decisions,ledger = (tables[k] for k in ('events','decisions','ledger'))
    audit_votes(check_rows(tables,raw,strategy),events,name)
    require(len(events)==len(decisions) and not decisions.source_id.duplicated().any(),'decision count')
    require(set(ledger.ticker)<=set(raw),'foreign ledger')
    by_id = {r.source_id:r for r in decisions.itertuples()}
    cancelled = set()
    for ticker,frame in raw.items():
        fills = fill_links(frame,ledger[ledger.ticker==ticker])
        exited = {k.timestamp.normalize():k.bar for k in fills.values() if not k.x}
        times,linked = pd.DatetimeIndex(frame.vremya),set()
        for event in events[events.ticker==ticker].itertuples():
            r = by_id[event.source_id]
            free = frame.position.iat[event.bar]==0 and exited.get(event.signal_date,len(frame))>event.bar
            reason = 'warmup' if event.signal_date.year<2015 else ('selected' if free else 'occupied_or_closed_day')
            require((r.ticker,r.bar,r.decision_time,r.action,r.reason)==
                    (ticker,event.bar,event.signal_time,'source',reason) and type(r.selected)==bool
                    and r.selected==(reason=='selected'),'decision')
            if r.selected:
                link_intent(event,frame,times,fills,linked,strategy)
                i = event.bar+1
                if i<len(frame) and (i not in fills or fills[i].source_id!=event.source_id):
                    cancelled.add((ticker,event.source_id,i,times[i],'fill_guard'))
        require(linked==set(fills),'unlinked ledger')
    cols = ['ticker','source_id','bar','timestamp','reason']
    actual = tables['cancellations'][cols]
    require(len(actual)==len(cancelled) and set(actual.itertuples(index=False,name=None))==cancelled,
            'cancelled orders')
