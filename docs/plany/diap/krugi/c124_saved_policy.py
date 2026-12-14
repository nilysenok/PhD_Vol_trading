"""Audit archived decisions against immutable prices, positions and closed slices."""
from collections import defaultdict
import pandas as pd
import numpy as np
from c118_saved_policy import audit_votes
from c110_spec import deadline
from c124_spec import DECISIONS, ORDERS, LEDGER, PROBES, strategy_for, CENTRES
from c124_signals import Observations, morning, rotation, protection, minutes, STEP


def require(ok,what):
    if not ok:
        raise ValueError('C124 saved '+what)


def check_table(frame,columns,expected,label):
    require(list(frame.columns)==columns,label+' columns')
    actual = list(frame.itertuples(index=False,name=None))
    require(len(actual)==len(expected) and sorted(actual)==sorted(expected),label)
    if actual:
        for field in ('selected','bar'):
            if field in columns:
                require(frame[field].dtype.kind in ('b' if field=='selected' else 'iu'),label+' type')


def availability(raw):
    dates = {}
    for ticker,frame in raw.items():
        x = frame.position.to_numpy()
        require(np.isin(x,[0.,1.]).all(),'non-binary')
        old = np.r_[0.,x[:-1]]
        # Book on the first opening and actual changes suffice for one slot.
        occupied = set(frame.loc[old>0,'den'])
        purchases = {r.den:r.vremya for r in frame.loc[x>old].itertuples()}
        dates[ticker] = occupied,purchases

    def free(t,at):
        occupied,purchases = dates[t]
        day = at.normalize()
        if day in purchases:
            return purchases[day]>=at
        return day not in occupied
    return free


def requests(tables,raw,o,mode,probes):
    free = availability(raw)
    points = defaultdict(lambda:defaultdict(list))
    for r in tables['crossings'].itertuples():
        if r.qualified:
            end = raw[r.ticker].vremya.iat[r.bar]+STEP
            if end.year>=2015:
                points[end.normalize()][r.ticker].append((end,r))
    expected,targets = [],{}
    if mode in ('1','EARLY','NOPEER'):
        for d,group in points.items():
            for t,events in group.items():
                ready = morning(o,t,d,events,mode!='NOPEER',0,probes)
                if ready:
                    at,targets[t,d] = ready
                    ok = free(t,at)
                    expected.append((t,at,'EARLY',ok,'selected' if ok else 'blocked'))
    if mode!='EARLY':
        for at,events in tables['events'].groupby('signal_time'):
            if at.year<2015:
                continue
            pool = {t for t in raw if free(t,at)}
            eligible = set(events.ticker)&pool
            out,add = '',''
            if mode in ('2','NEUTRAL') and eligible:
                out,add = rotation(o,at.normalize(),pool,eligible,points[at.normalize()],
                                   mode=='NEUTRAL',0,probes)
            for t in events.ticker:
                reason = 'blocked' if t not in pool else 'replaced' if t==out else 'selected'
                expected.append((t,at,'NIGHT',reason=='selected',reason))
            if add:
                expected.append((add,at,'SWAP',True,'selected'))
    check_table(tables['decisions'],DECISIONS,expected,'decisions')
    return targets


def exit_link(o,t,i,route,target,mode,strategy,probes):
    stamps,_,_,opens = o.raw[t]
    f = stamps[i]
    day = f.normalize()
    if route=='EARLY':
        cap = day+minutes(1020)
        for start in stamps[i:stamps.searchsorted(cap)]:
            if start+STEP>=cap:
                break
            c = o.observation(t,start+STEP)
            if c is not None and c>=target:
                j = stamps.searchsorted(start+STEP)
                if j<len(stamps) and stamps[j]<cap:
                    return j,'target'
                break
        return stamps.searchsorted(cap),'time'
    end = stamps.searchsorted(deadline(f,strategy))
    if mode in ('3','UNCOND'):
        early = protection(o,t,f,float(opens[i]),mode=='UNCOND',0,probes)
        if early is not None:
            j = stamps.searchsorted(early)
            if j<end and stamps[j]<day+minutes(1140):
                return j,'early_exit'
    return end,'cap'


def verify_policy(tables,meta,raw,name,view_name):
    require(meta['policy_id']==name and type(meta['offset']) is int and meta['offset']==0 and
            view_name=='primary','policy or offset')
    strategy = strategy_for(name)
    mode = name[-1] if name in CENTRES else name[5:-3]
    audit_votes(tables,raw,'C118:'+strategy+'-1')
    native = tables['source_native']
    o = Observations({t:dict(bars=b,standard=native.loc[native.ticker==t]) for t,b in raw.items()},None)
    probes,orders,fills = [],[],[]
    targets = requests(tables,raw,o,mode,probes)
    horizon = max(b.vremya.max() for b in raw.values())+STEP
    previous = {}
    for r in tables['decisions'].sort_values('decision_time').itertuples():
        if not r.selected:
            continue
        t,at,route = r.ticker,r.decision_time,r.route
        b = raw[t]
        day = at.normalize()
        times = o.raw[t][0]
        left,right = (at,day+minutes(840)) if route=='EARLY' else (day+minutes(1100),day+minutes(1140))
        i = times.searchsorted(left)
        if i==len(b) or times[i]>=right:
            orders.append((t,at,route,'pending' if horizon<right else 'expired',-1))
            continue
        div = bool(b.zapret_div.iat[i])
        orders.append((t,at,route,'div' if div else 'filled',i))
        if div:
            continue
        require(t not in previous or previous[t]<day,'slot overlap')
        j,why = exit_link(o,t,i,route,targets.get((t,day)),mode,strategy,probes)
        previous[t] = times[j].normalize() if j<len(times) else pd.Timestamp.max
        for k,x,reason in ((i,1.,'entry'),(j,0.,why)):
            if k<len(b):
                fills.append((t,at,route,k,times[k],x,.0005,float(b.open.iat[k]),reason))
    check_table(tables['orders'],ORDERS,orders,'orders')
    check_table(tables['probes'],PROBES,probes,'probes')
    check_table(tables['ledger'],LEDGER,fills,'ledger')
    changes = []
    for t,b in raw.items():
        x = b.position.to_numpy()
        changes.extend((t,k,x[k]) for k in np.flatnonzero(np.diff(x,prepend=0.)))
    require(sorted(changes)==sorted((r[0],r[3],r[5]) for r in fills),'position path')
