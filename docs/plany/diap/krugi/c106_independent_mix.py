"""Independent actual participation/UNION/netting reducer, no shadow prices."""
import copy
import math
import pandas as pd


def initial():
    return dict(x=0.,participants={1:None,2:None},union_day=None,
                first_union_time=None,blocked_day=None)


def admit(state,batch,alpha,time):
    state = copy.deepcopy(state);time = pd.Timestamp(time)
    actual = [r for r in batch if r.get('potential',True)]
    dates = {pd.Timestamp(r.get('signal_date',time-pd.Timedelta(minutes=10))).normalize() for r in actual}
    if len(dates)>1:raise ValueError('Mixed signal dates')
    day = next(iter(dates),None)
    first = bool(actual) and state['union_day']!=day
    if first:state.update(union_day=day,first_union_time=time)
    intents = {1:False,2:False}
    for r in actual:
        e = r['expert']
        intents[e] = bool(day.year>=2015 and state['blocked_day']!=time.normalize()
            and (state['x']>0 or first) and r['entry_eligible'] and alpha[e]>0)
    return state,intents


def eligible(row,time):
    start = pd.Timestamp(row['signal_start']);date = pd.Timestamp(row['signal_date']).normalize()
    minute = start.hour*60+start.minute
    return bool(row['positive_signal'] and row['entry_eligible'] and time.year>=2015
                and date.weekday()<5 and start.normalize()==date==time.normalize()
                and 660<=minute<=1070 and start+pd.Timedelta(minutes=10)<=time<pd.Timestamp(row['cap']))


def transition(state,directives,alpha,time,div_ban=False,cap_due=False):
    if set(alpha)!={0,1,2} or any(not math.isfinite(float(v)) or v<0 for v in alpha.values()) or alpha[1]+alpha[2]>1:
        raise ValueError('Invalid alpha')
    s = copy.deepcopy(state);time = pd.Timestamp(time);old = float(s['x'])
    if cap_due:
        s.update(x=0.,participants={1:None,2:None})
        if old>0:s['blocked_day']=time.normalize()
        return s,abs(old)
    if not directives:return s,0.
    proposed = dict(s['participants']);new = set();u = {}
    if len({r['expert'] for r in directives})!=len(directives):raise ValueError('Duplicate expert')
    for r in directives:
        e = r['expert'];position = r['position'];identity = r['campaign_id']
        if e not in (1,2) or position not in (0,1):raise ValueError('Nonunit shadow')
        u[e] = position
        if not position and r['executed']:proposed[e]=None
        if position and proposed[e] is not None and proposed[e]!=identity:raise ValueError('Unreset campaign')
        adding = (r['kind']=='ENTRY' and r['executed'] and r['admission_intent']
                  and s['blocked_day']!=time.normalize() and r['entry_time'] is not None
                  and pd.Timestamp(r['entry_time'])==time and alpha[e]>0)
        if position and adding and eligible(r,time):
            proposed[e]=identity;new.add(e)
    def target():
        result = 0.
        for e in (1,2):
            if proposed[e] is not None:
                if e not in u:raise ValueError('Missing explicit directive')
                result += alpha[e]*u[e]
        if not math.isfinite(result) or not 0<=result<=1:raise ValueError('Invalid target')
        return result
    y = target()
    if div_ban and y>old:
        for e in new:proposed[e]=None
        y = target()
        if y>old:raise ValueError('Existing div increase')
    s.update(x=y,participants=proposed)
    if old>0 and y==0:s.update(participants={1:None,2:None},blocked_day=time.normalize())
    return s,abs(y-old)
