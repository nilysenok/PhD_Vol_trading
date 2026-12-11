"""Own C106 four immutable source policies; never filters by future fills."""
import numpy as np
import pandas as pd
from c104_independent_patterns import prepare as common,ready
from c106_independent_models import price_steps,contact_step
from c106_independent_patterns import confirmations,compress,ihs

PARAMETERS = {'S5-1':2,'S5-2':2,'S6-1':2,'S6-2':2}


def prepare(raw,ticker='T'):
    ctx = common(raw);b = ctx['bars'];stats = price_steps(raw)
    ctx['ticker'] = str(ticker);ctx['gamma_stats'] = stats
    ctx['days']['gamma'] = [stats[pd.Timestamp(day)]['gamma'] for day in ctx['days'].index]
    ctx['gamma'] = np.array([stats[pd.Timestamp(day)]['gamma'] for day in b.den])
    ctx['positive_count'] = b.vplus.gt(0).groupby(b.den).cumsum().to_numpy()
    return ctx


def event(ctx,i,name,p,target,stop,guard,**fields):
    row = ctx['bars'].iloc[i]
    identity = name+'|'+ctx['ticker']+'|'+row.decision_time.isoformat()
    return dict(bar=i,signal_bar=i,signal_time=row.decision_time,decision_time=row.decision_time,
        bar_start=row.vremya,signal_date=row.den,source_id=identity,campaign_id=identity,
        ticker=ctx['ticker'],name=name,parameter=p,mode='barrier',target=float(target),
        stop=float(stop),cap=row.den+pd.Timedelta(hours=18),price_guard=bool(guard),**fields)


def pattern_events(ctx,name,m):
    b = ctx['bars'];stream = confirmations(ctx,m);lookup = {};events = [];journal = []
    for x in stream:lookup.setdefault(x['confirmation_bar'],[]).append(x)
    for day,part in b.groupby('den'):
        level = ctx['days'].loc[day]
        if not ready(level):continue
        sequence = [];arm = None;done = False;previous = None
        for i,row in part.iterrows():
            changed = False
            for item in lookup.get(i,[]):
                updated = compress(sequence,item)
                changed |= updated!=sequence
                sequence = updated
            if row.vplus<=0:continue
            if not done and arm is None and changed:
                frozen = ihs(sequence,name[:2],P=level.P,S1=level.S1,
                             vwap=ctx['vwap'],positive_count=ctx['positive_count'])
                if frozen is not None:
                    arm = dict(frozen,arm_bar=i)
                    journal.append(dict(bar=i,action='arm',B=arm['B'],stop=arm['stop'],target=arm['target']))
            if arm is not None and not done:
                if row.close<=arm['stop']:
                    done = True;journal.append(dict(bar=i,action='cancel'))
                elif i>arm['arm_bar'] and previous is not None and previous<=arm['B']<row.close:
                    events.append(event(ctx,i,name,m,arm['target'],arm['stop'],arm['B']<row.close<arm['target'],B=arm['B']))
                    done = True
            previous = row.close
    return events,dict(extrema=pd.DataFrame(stream),patterns=pd.DataFrame(journal))


def contact_events(ctx,name,k):
    b = ctx['bars'];events = [];journal = []
    for day,part in b.groupby('den'):
        level = ctx['days'].loc[day];zone = None;state = {}
        for i,row in part.iterrows():
            if row.vplus<=0:continue
            if zone is None:
                gamma = ctx['gamma'][i]
                if not ready(level) or not np.isfinite(gamma) or gamma<=0:continue
                if name.startswith('S5'):z,target = level.P,level.R1
                else:
                    if ctx['positive_count'][i]<6:continue
                    z = ctx['vwap'][i];target = z+3*gamma
                lower,upper = z-gamma,z+gamma
                if not np.isfinite([z,target,lower,upper]).all() or not 0<lower<upper<target:continue
                zone = dict(Z=float(z),lower=float(lower),upper=float(upper),target=float(target),gamma=float(gamma))
                state,_ = contact_step({},row.close,lower,upper,k)
                journal.append(dict(bar=i,action='initialize',**zone))
                continue
            state,hit = contact_step(state,row.close,zone['lower'],zone['upper'],k)
            journal.append(dict(bar=i,action='transition',state=state['phase'],count=state['n']))
            if hit:
                events.append(event(ctx,i,name,k,zone['target'],zone['lower'],zone['upper']<=row.close<zone['target'],Z=zone['Z'],gamma=zone['gamma']))
    return events,dict(contacts=pd.DataFrame(journal))


def generate(raw,name,parameter=None,context=None,ticker='T'):
    ctx = prepare(raw,ticker) if context is None else context
    p = PARAMETERS[name] if parameter is None else parameter
    if name.endswith('1'):events,aux = pattern_events(ctx,name,int(p))
    else:events,aux = contact_events(ctx,name,int(p))
    return dict(name=name,parameter=p,ticker=ctx['ticker'],events=pd.DataFrame(events),aux=aux)
