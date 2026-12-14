"""Audit recorded C121 campaigns against immutable source events and observed bars."""
import numpy as np
import pandas as pd
from c107_independent_book import _one, best5_tables, _bars
from c110_spec import deadline
from c114_votes import first_damage
from c121_spec import strategy_for, views_for, DECISIONS, ACTIONS, MODES, LEDGER

STEP = pd.Timedelta(minutes=10)
DAY = pd.Timedelta(hours=18)


def check(table,columns,rows):
    if list(table.columns)!=columns or len(table)!=len(rows):
        raise ValueError('C121 saved trace schema/count '+str(columns))
    actual = list(table.itertuples(index=False,name=None))
    for a,b in zip(sorted(actual),sorted(rows)):
        for value,want in zip(a,b):
            if value!=want or (isinstance(want,(int,bool,float)) and type(want)!=type(value)):
                raise ValueError('C121 saved trace mismatch '+str((a,b)))


def accounting(tables,raw):
    campaigns = []
    for t,b in raw.items():
        campaigns.extend(_one(t,b,b.position.to_numpy(float))[3])
    trades = tables['trades']
    if len(campaigns)!=len(trades):
        raise ValueError('C121 whole campaign cardinality')
    if not campaigns:
        if len(tables['best5_selected']) or len(tables['best5_ranking']):
            raise ValueError('C121 cash campaign mismatch')
        return
    wanted = pd.DataFrame(campaigns)
    keys = ['ticker','vhod']
    def ordered(f):
        return f.sort_values(keys).reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(ordered(wanted),ordered(trades[wanted.columns]),
            check_dtype=False,atol=2e-12,rtol=0.)
        for k,b in best5_tables(tables['dni'],trades).items():
            pd.testing.assert_frame_equal(tables[k][b.columns].reset_index(drop=True),
                b.reset_index(drop=True),check_dtype=False,atol=2e-12,rtol=0.)
    except AssertionError as error:
        raise ValueError('C121 whole campaign/W5 mismatch') from error


def votes(raw,levels):
    grid = pd.DatetimeIndex(np.unique(np.concatenate([b.vremya.values for b in raw.values()])))+STEP
    grid = grid[grid.year>=2015]
    totals = np.zeros((4,len(grid)),int)
    for t,b in raw.items():
        times = pd.DatetimeIndex(b.vremya)
        j = times.searchsorted(grid)-1
        active = (j>=0)&(b.position.to_numpy()[j]>0)
        totals[0] += active
        q = np.flatnonzero(b.volume.to_numpy()>0)
        if not len(q):
            continue
        stamps = times[q]+STEP
        loc = stamps.searchsorted(grid,side='right')-1
        fresh = active&(loc>=0)&(grid.normalize()==stamps[loc].normalize())&(grid-stamps[loc]<=2*STEP)
        totals[1] += fresh
        price = b.close.to_numpy()[q[loc]]
        totals[2] += fresh&(price<levels[t][j])
        totals[3] += fresh&(price>levels[t][j])
    red = False
    changes = []
    for i,(m,n,b,g) in enumerate(totals.T):
        if not m or (m>=2 and n==m):
            new = bool(m and (g<m if red else b*2>m))
            if red!=new:
                red = new
                changes.append((grid[i],'RED' if red else 'NORMAL',int(m),int(b),int(g)))
    return changes


def entries(raw,tables,end):
    selected,decisions,actions,levels = {},[],[],{}
    for t,b in raw.items():
        index = pd.DatetimeIndex(b.vremya)
        x = b.position.to_numpy()
        if not index.is_monotonic_increasing or index.hasnans or not np.isin(x,[0,.5,1.]).all():
            raise ValueError('C121 chronology/position')
        old = np.r_[0.,x[:-1]]
        exits = np.flatnonzero((old!=0)&(x==0))
        sold = set(index[exits].normalize())
        levels[t] = np.full(len(b),np.nan)
        selected[t] = {}
        for e in tables['events'].loc[tables['events'].ticker==t].itertuples():
            if e.signal_date.year<2015:
                why = 'warmup'
            elif not e.admission_ready:
                why = e.reason
            elif x[e.bar] or e.signal_date in sold:
                why = 'occupied'
            else:
                why = 'selected'
                i = int(index.searchsorted(e.signal_time))
                limit = e.signal_date+DAY
                if i>=len(index) or index[i]>=limit:
                    if end>=limit:
                        actions.append((t,e.source_id,limit,'expired'))
                elif b.zapret_div.iloc[i]:
                    actions.append((t,e.source_id,index[i],'div'))
                else:
                    selected[t][i] = e
                    k = exits.searchsorted(i)
                    stop = exits[k] if k<len(exits) else len(b)
                    levels[t][i:stop] = e.L_star
            decisions.append((t,e.source_id,int(e.bar),e.signal_time,why,why=='selected'))
        if list(selected[t])!=np.flatnonzero((old==0)&(x>0)).tolist():
            raise ValueError('C121 entry/source mismatch')
    check(tables['decisions'],DECISIONS,decisions)
    return selected,levels,actions


def targets(kind,e,b,index,i,cap,end,modes,actions,g):
    key = e.ticker,e.source_id
    requests = {}
    if kind=='1':
        total = 0.
        for j in range(i,int(index.searchsorted(cap-STEP))):
            total += g[j]
            if b.volume.iloc[j]>0 and total-.00025>=.0005 and b.close.iloc[j]>=e.L_star:
                actions.append((*key,index[j]+STEP,'add'))
                requests[j+1] = (1.,'add')
                break
    elif kind in ('2','roll') and cap<=end:
        j = int(index.searchsorted(cap))
        good = index[j-1]+STEP==cap and b.volume.iloc[j-1]>0 and (
            b.close.iloc[j-1]>max(e.L_star,b.open.iloc[i]))
        if good or kind=='roll':
            actions.append((*key,cap,'renew'))
            requests[j] = (.5,'renew')
            cap = cap.normalize()+DAY
    elif kind=='3':
        left,right = modes.index.searchsorted(index[i],side='right'),modes.index.searchsorted(cap)
        for stamp,mode in modes.iloc[left:right].items():
            requests[int(index.searchsorted(stamp))] = (.5,'reduce') if mode=='RED' else (1.,'restore')
    return requests,int(index.searchsorted(cap))


def audit_one(t,b,selected,strategy,kind,half,modes,end,actions,ledger):
    index = pd.DatetimeIndex(b.vremya)
    x = b.position.to_numpy(float)
    g = _bars(b,x)[2]
    actual = np.flatnonzero(np.diff(x,prepend=0.))
    fills = []
    for i,e in selected.items():
        cap = deadline(index[i],strategy)
        prior = int(modes.index.searchsorted(index[i],side='right'))
        red = prior>0 and modes.iloc[prior-1]=='RED'
        start = .5 if half or kind=='1' or red else 1.
        req,stop = targets(kind,e,b,index,i,cap,end,modes,actions,g)
        req[i] = start,'entry'
        req[stop] = 0.,'exit'
        old = 0.
        for j,(goal,reason) in sorted(req.items()):
            if j>stop or j>=len(x) or goal==old:
                continue
            if goal>old and b.zapret_div.iloc[j]:
                actions.append((t,e.source_id,index[j],'div'))
                continue
            if x[j]!=goal:
                raise ValueError('C121 saved target/position mismatch')
            ledger.append((t,e.source_id,int(j),index[j],old,goal,.0005*abs(goal-old),
                           float(b.open.iloc[j]),reason))
            fills.append(j)
            old = goal
    if actual.tolist()!=fills:
        raise ValueError('C121 unlinked fractional transitions')


def verify_policy(tables,meta,raw,name,view_name):
    if (meta.get('policy_id')!=name or type(meta.get('offset'))!=int or meta['offset']!=0
            or view_name not in views_for(name)):
        raise ValueError('C121 saved policy identity')
    if first_damage(raw):
        raise ValueError('C121 corrupted saved OHLCV')
    end = max(b.vremya.max() for b in raw.values())+STEP
    selected,levels,actions = entries(raw,tables,end)
    kind = 'roll' if ':ROLL-' in name else 'base' if ':B0-' in name else name[-1]
    changes = votes(raw,levels) if kind=='3' else []
    check(tables['modes'],MODES,changes)
    modes = pd.Series([c[1] for c in changes],index=pd.DatetimeIndex([c[0] for c in changes]),dtype=object)
    ledger = []
    for t,b in raw.items():
        audit_one(t,b,selected[t],strategy_for(name),kind,view_name=='half',modes,end,actions,ledger)
    check(tables['ledger'],LEDGER,ledger)
    check(tables['actions'],ACTIONS,actions)
    accounting(tables,raw)
