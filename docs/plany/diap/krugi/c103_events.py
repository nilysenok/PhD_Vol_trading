"""C103 close-time events and fit journals on one ticker; no I/O."""
import numpy as np
import pandas as pd
from c103_inputs import prepare,complete_blocks
from c103_models import fit_ols,bernoulli

NAMES = ('S5-1','S5-2','S5-3','S6-1','S6-2','S6-3')
CENTRES = dict(zip(NAMES,(.05,60,.5,.0015,.05,.0015)))


def event(bar,b,day,target,lower,eligible=True,reason='',six=False,hourly=False):
    t = b.vremya.iloc[bar]
    return dict(signal_bar=bar,signal_time=t+pd.Timedelta(minutes=10),
        target=target,lower=lower,eligible=bool(eligible),reason=reason,
        six_close=bool(six),hourly=bool(hourly),
        expected_entry=t.floor('h')+pd.Timedelta(hours=1) if hourly else pd.NaT,
        cap=t.floor('h')+pd.Timedelta(hours=2) if hourly else
        day+pd.Timedelta(hours=18))


def ready(d):
    return np.isfinite(d.atr20) and d.atr20>0 and np.isfinite(d.vol20) and d.vol20>0


def round_level(previous,support):
    if not np.isfinite(previous) or previous<=0:
        return np.nan
    k = int(np.floor(np.log10(previous)))
    grid = sorted({a*10.**power for power in range(k-2,k+2) for a in (1,2,2.5,5)})
    return min(grid,key=lambda value:(abs(value-support),value))


def round_events(ctx,r):
    b,days = ctx['bars'],ctx['days']
    out = []
    for day,indices in b.groupby('den').indices.items():
        d = days.loc[day]
        if day.weekday()>=5 or not ready(d):
            continue
        level = round_level(d['close'],d.S1)
        if not np.isfinite(level) or abs(level-d.S1)>.10*d.atr20:
            continue
        armed = None
        for i in indices:
            row = b.iloc[i]
            if armed is None:
                if row.vplus>0 and row.close<level-r*d.atr20:
                    armed = i
            elif i>armed:
                if row.vplus>0 and row.close>level:
                    out.append(event(i,b,day,d.P,level-.25*d.atr20,
                        d.P>row.close,'round_return'))
                    break
                if i-armed>=6:
                    break
    return out,[],[]


def finish_experience(active,b,i):
    row = b.iloc[i]
    end = row.decision_time
    timeout = active['day']+pd.Timedelta(hours=18)
    if row.den!=active['day'] or end>timeout:
        return dict(label_end=timeout,win=False,signal_bar=active['bar'])
    if row.vplus>0 and (row.close>=active['P'] or row.close<=active['S2']):
        return dict(label_end=end,win=bool(row.close>=active['P']),signal_bar=active['bar'])
    if i-active['bar']>=6 or end>=timeout:
        return dict(label_end=min(end,timeout),win=False,signal_bar=active['bar'])
    return None


def passage_events(ctx,r):
    b,days = ctx['bars'],ctx['days']
    out,fits,labels,active = [],[],[],None
    seen = set()
    for i,row in b.iterrows():
        if active is not None and i>active['bar']:
            finished = finish_experience(active,b,i)
            if finished is not None:
                labels.append(finished)
                active = None
        d = days.loc[row.den]
        if i==0 or row.den!=b.den.iloc[i-1] or row.minute>=1080 or row.vplus<=0 or row.den.weekday()>=5:
            continue
        geometry = np.isfinite(d[['P','S1','S2']].to_numpy(float)).all()
        touch = geometry and b.close.iloc[i-1]>d.S1 and d.S2<row.close<=d.S1
        if not touch or row.den in seen:
            continue
        seen.add(row.den)
        if active is not None:
            continue
        probability,journal = bernoulli(labels,row.decision_time,int(r))
        journal.update(fit_time=row.decision_time,signal_bar=i,p_hat=probability)
        fits.append(journal)
        g,l = np.log(d.P/row.close),np.log(row.close/d.S2) if d.S2>0 else np.nan
        accepted = ready(d) and probability is not None and g>0 and l>0
        accepted = accepted and probability*g-(1-probability)*l>.0015
        out.append(event(i,b,row.den,d.P,d.S2,accepted,'first_passage',six=True))
        active = dict(day=row.den,bar=i,P=d.P,S2=d.S2)
    if active is not None and b.decision_time.iloc[-1]>=active['day']+pd.Timedelta(hours=18):
        labels.append(dict(label_end=active['day']+pd.Timedelta(hours=18),
            win=False,signal_bar=active['bar']))
    return out,fits,labels


def impact_events(ctx,r):
    b,days = ctx['bars'],ctx['days']
    standard = b[(b.minute>=600)&(b.minute<1140)&(b.vremya.dt.weekday<5)]
    blocks = complete_blocks(standard,30)
    out = []
    if blocks.empty:
        return out,[],[]
    lookup = blocks.set_index('bar').to_dict('index')
    for day,indices in b.groupby('den').indices.items():
        d,previous,armed = days.loc[day],None,None
        if day.weekday()>=5 or not ready(d):
            continue
        for i in indices:
            row = b.iloc[i]
            if armed is not None and i>armed:
                if row.vplus>0 and row.close<=d.S2:
                    break
                if row.vplus>0 and row.close>b.close.iloc[i-1]:
                    out.append(event(i,b,day,d.P,d.S2,True,'impact_recovery'))
                    break
                if i-armed>=3:
                    break
            current = lookup.get(i)
            if current is None or armed is not None:
                continue
            adjacent = previous is not None and current['start']==previous['end']
            if adjacent and current['q']>0 and previous['q']>0:
                ra,rb = previous['r'],current['r']
                qa,qb = previous['q']/d.vol20,current['q']/d.vol20
                if row.vplus>0 and ra<0 and rb<0 and qb>=qa and (-rb)/qb<=r*(-ra)/qa and d.S1<=row.close<d.P:
                    armed = i
            previous = current
    return out,[],[]


def phase_events(ctx,r):
    b,days = ctx['bars'],ctx['days']
    out = []
    for day,indices in b.groupby('den').indices.items():
        d = days.loc[day]
        if day.weekday()>=5 or not ready(d) or not np.isfinite(d.opening) or not d.opening<d.previous_close-.1*d.atr20:
            continue
        total,weighted,previous = 0.,0.,np.nan
        for i in indices:
            row = b.iloc[i]
            if row.minute<630:
                continue
            if row.vplus>0:
                total += row.vplus
                weighted += row.typical*row.vplus
            value = weighted/total if total>0 else np.nan
            if row.vplus>0 and previous<=d.opening and value>d.opening+r*d.atr20:
                lower = d.opening-.25*d.atr20
                out.append(event(i,b,day,d.previous_close,lower,
                    lower<row.close<d.previous_close,'phase_reclaim'))
                break
            previous = value
    return out,[],[]


def model_events(ctx,name,r):
    b,days,h = ctx['bars'],ctx['days'],ctx['hours'].copy()
    if h.empty:
        return [],[],[]
    h['interaction'] = h.v*h.r
    h['N'] = [days.at[t.normalize(),'previous_N'] for t in h.start]
    h['D'] = [days.at[t.normalize(),'previous_D'] for t in h.start]
    h['features_defined'] = h.volume_ready if name=='S6-1' else [
        bool(days.at[t.normalize(),'phase_defined']) for t in h.start]
    columns = ['r','interaction'] if name=='S6-1' else ['N','D','z']
    out,fits,seen = [],[],set()
    samples = h[(h.q>0)&h.features_defined]
    for j,row in h.iterrows():
        day = row.start.normalize()
        if row.q<=0 or not row.features_defined:
            fits.append(dict(fit_time=row.end,label_end_max=pd.NaT,n=0,rank=0,coef=None,
                signal_bar=int(row.bar),reason='zero_hour_volume' if row.q<=0 else 'undefined_current_features'))
            continue
        coef,journal = fit_ols(samples,row.start,row.end,columns)
        journal.update(signal_bar=int(row.bar))
        fits.append(journal)
        if coef is None or not row.last_positive:
            continue
        mu = float(np.r_[1.,row[columns].to_numpy(float)]@coef)
        if day.weekday()>=5 or not mu>r or (name=='S6-1' and not row.z<0) or day in seen:
            continue
        seen.add(day)
        d = days.loc[day]
        out.append(event(int(row.bar),b,day,np.nan,np.nan,ready(d),
            'return_prediction',hourly=True))
    return out,fits,h.to_dict('records')


def diagnostics(ctx,name):
    rows = []
    observed_end = ctx['bars'].groupby('den').decision_time.max()
    for day,d in ctx['days'].iterrows():
        reason = 'available' if ready(d) else 'undefined_or_nonpositive_AQ'
        if day.weekday()>=5:
            reason = 'weekend_no_new_event'
        elif name=='S5-1':
            level = round_level(d['close'],d.S1)
            if not np.isfinite(d['close']) or d['close']<=0:
                reason = 'invalid_previous_standard_close'
            elif ready(d) and abs(level-d.S1)>.1*d.atr20:
                reason = 'no_round_alignment'
        elif name=='S6-2' and d.get('opening_count',0)<2:
            reason = 'fewer_than2_opening_positive_bars'
        rows.append(dict(day=day,reason=reason,opening_positive_bars=int(d.get('opening_count',0)),
            previous_phase_defined=bool(d.get('phase_defined',False)),entry_AQ_ready=bool(ready(d)),
            observed_through=observed_end.at[day]))
    return pd.DataFrame(rows)


def generate(raw,name,parameter=None,context=None):
    if name not in NAMES:
        raise ValueError(name)
    r = CENTRES[name] if parameter is None else parameter
    ctx = prepare(raw) if context is None else context
    if name=='S5-1':
        result = round_events(ctx,r)
    elif name=='S5-2':
        result = passage_events(ctx,r)
    elif name=='S5-3':
        result = impact_events(ctx,r)
    elif name=='S6-2':
        result = phase_events(ctx,r)
    else:
        result = model_events(ctx,name,r)
    events,fits,labels = result
    return dict(events=pd.DataFrame(events),fits=pd.DataFrame(fits),labels=pd.DataFrame(labels),
        diagnostics=diagnostics(ctx,name))
