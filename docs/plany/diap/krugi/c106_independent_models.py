"""Own C106 price-step/contact/closed-campaign allocation reducers; pure."""
import math
import bisect
import numpy as np
import pandas as pd


def price_steps(raw):
    b = raw.copy();b['vremya'] = pd.to_datetime(b.vremya)
    b['date'] = b.vremya.dt.normalize()
    standard = b[(b.vremya.dt.weekday<5)&(b.vremya.dt.hour>=10)&(b.vremya.dt.hour<19)]
    sums = []
    for day,part in standard.groupby('date',sort=True):
        prices = part.loc[part.volume>0,'close'].to_numpy(float)
        change = np.abs(np.diff(prices))
        sums.append((day,float(change.sum()),len(change)))
    result = {}
    observed = [r[0] for r in sums]
    for day in sorted(b.date.unique()):
        stop = bisect.bisect_left(observed,pd.Timestamp(day))
        previous = sums[max(0,stop-20):stop]
        pairs = sum(r[2] for r in previous)
        total = sum(r[1] for r in previous)
        gamma = total/pairs if len(previous)==20 and pairs else np.nan
        valid = np.isfinite(gamma) and gamma>0
        result[pd.Timestamp(day)] = dict(gamma=float(gamma) if valid else np.nan,
            total=total,pairs=pairs,dates=[r[0] for r in previous],valid=bool(valid))
    return result


def contact_step(state,close,lower,upper,k=2,positive=True):
    s = dict(phase=None,n=0,**state) if not state else dict(state)
    event = False
    if not positive:
        return s,event
    if s.get('phase') is None:
        s.update(phase='WAIT_ABOVE',n=0)
    elif s['phase']=='WAIT_ABOVE':
        if close>upper:s['phase']='ARMED'
    elif s['phase']=='ARMED':
        if close<=lower:s['phase']='CANCELLED'
        elif close<=upper:s['phase']='INSIDE'
    elif s['phase']=='INSIDE':
        if close<=lower:s['phase']='CANCELLED'
        elif close>=upper:
            s['n'] += 1
            event = s['n']==k
            s['phase'] = 'DONE' if event else 'ARMED' if close>upper else 'WAIT_ABOVE'
    return s,event


def score(campaigns,day):
    cutoff = pd.Timestamp(day).normalize();rows = []
    for campaign in campaigns:
        end = campaign.get('exit_time')
        if (end is None or pd.isna(end) or pd.Timestamp(end)>=cutoff
                or pd.Timestamp(campaign['entry_time'])<pd.Timestamp('2014-01-01')):
            continue
        entry,exit_ = float(campaign['entry_price']),float(campaign['exit_price'])
        if not np.isfinite([entry,exit_]).all() or min(entry,exit_)<=0:
            raise ValueError('Invalid closed shadow prices')
        fees = 0.
        for delta in campaign['deltas']:fees += .0005*abs(float(delta))
        reward = math.log(exit_/entry)-fees
        if not np.isfinite(reward):raise ValueError('Nonfinite shadow score')
        rows.append((pd.Timestamp(end),tuple(campaign['campaign_id']),reward))
    rows.sort(key=lambda r:(r[0],*r[1]))
    aggregate = 0.
    for row in rows:aggregate += row[2]
    aggregate /= 17.
    if not np.isfinite(aggregate):raise ValueError('Nonfinite aggregate score')
    return dict(G=aggregate,count=len(rows),selected_ids=[r[1] for r in rows])


def allocation(first,second,day,beta=1.):
    one,two = score(first,day),score(second,day)
    values = [0.,float(beta)*one['G'],float(beta)*two['G']]
    if not np.isfinite(values).all():raise ValueError('Nonfinite softmax argument')
    maximum = max(values)
    weights = [math.exp(v-maximum) for v in values]
    denominator = weights[0]+weights[1]+weights[2]
    alpha = {e:weights[e]/denominator for e in range(3)}
    return dict(day=pd.Timestamp(day).normalize(),G1=one['G'],G2=two['G'],
                alpha=alpha,first=one,second=two,cutoff=pd.Timestamp(day).normalize())


def alpha_history(first,second,dates,beta=1.):
    rows = []
    for expert,table in enumerate((first,second),1):
        for r in table.to_dict('records'):
            if pd.notna(r.get('exit_time')) and pd.Timestamp(r['entry_time'])>=pd.Timestamp('2014-01-01'):
                rows.append(dict(r,expert=expert))
    rows.sort(key=lambda r:(pd.Timestamp(r['exit_time']),r['expert'],str(r['ticker']),pd.Timestamp(r['signal_time'])))
    pointer = 0;totals = {1:0.,2:0.};selected = {1:[],2:[]};output = []
    for day in sorted(set(pd.Timestamp(d).normalize() for d in dates)):
        while pointer<len(rows) and pd.Timestamp(rows[pointer]['exit_time'])<day:
            r = rows[pointer];entry = float(r['entry_price']);exit_ = float(r['exit_price'])
            if not np.isfinite([entry,exit_]).all() or min(entry,exit_)<=0:raise ValueError('Bad closed price')
            fees = float(r['fees'])
            if not np.isfinite(fees) or fees<0:raise ValueError('Bad available fee')
            g = math.log(exit_/entry)-fees
            if not np.isfinite(g):raise ValueError('Bad available reward')
            e = r['expert'];totals[e] += g
            selected[e].append(r.get('execution_id',r['campaign_id']));pointer += 1
        g1,g2 = totals[1]/17.,totals[2]/17.;scores = [0.,beta*g1,beta*g2]
        if not np.isfinite(scores).all():raise ValueError('Bad aggregate')
        maximum = max(scores);p = [math.exp(z-maximum) for z in scores]
        denominator = (p[0]+p[1])+p[2]
        output.append(dict(day=day,cutoff=day,G1=g1,G2=g2,a0=p[0]/denominator,a1=p[1]/denominator,a2=p[2]/denominator,
            n1=len(selected[1]),n2=len(selected[2]),selected1=list(selected[1]),selected2=list(selected[2])))
    return pd.DataFrame(output)
