"""Own C110 observed postentry inventory-release clock; no frame/date lookahead."""
import math
import pandas as pd


def next_weekday(date,n=1,minute=600):
    date=pd.Timestamp(date).normalize();count=0
    while count<n:
        date+=pd.Timedelta(days=1)
        if date.weekday()<5:count+=1
    return date+pd.Timedelta(minutes=minute)


def campaign(event,entry_time,bar,centre,mode,parameter=None):
    strategy=event['source_id'].split('|')[1]
    m3=centre.endswith('3');minute=1080 if m3 else 630 if strategy=='S5' else 610
    date=pd.Timestamp(entry_time).normalize();primary=next_weekday(date,minute=minute)
    q0=float(event['Q0']);level=float(event['L_star'])
    if not math.isfinite(q0) or q0<=0 or not math.isfinite(level):raise ValueError('invalid frozen clock input')
    fraction=.1 if parameter is None or not m3 else parameter
    if m3 and fraction not in (.05,.1,.2):raise ValueError('undeclared volume parameter')
    return dict(campaign_id=centre+'|'+event['source_id'],source_id=event['source_id'],
        entry_time=pd.Timestamp(entry_time),entry_date=date,entry_bar=bar,
        cap=min(primary,next_weekday(date,6,600)),m3=m3,L_star=level,q=fraction*q0,
        V=0.,S=0.,accepted=False,clock_start_date=None,mode=mode)


def observe_open(state,time):
    date=pd.Timestamp(time).normalize()
    if state['m3'] and date>state['entry_date'] and state['clock_start_date'] is None:
        state['clock_start_date']=date


def observe_close(state,row):
    if not state['m3'] or row.den<=state['entry_date']:return None
    if not math.isfinite(row.volume):raise ValueError('nonfinite clock volume')
    price=((row.high+row.low)+row.close)/3.
    if not math.isfinite(price) or price<=0 or not math.isfinite(row.close):raise ValueError('invalid clock price')
    v=max(float(row.volume),0.)
    if v==0:return None
    if state['clock_start_date'] is None:raise ValueError('clock without observed open')
    state['V']+=v;state['S']+=price*v
    if not math.isfinite(state['V']) or not math.isfinite(state['S']):raise ValueError('clock accumulator overflow')
    ratio=state['S']/state['V']
    if not math.isfinite(ratio):raise ValueError('clock ratio invalid')
    if not state['accepted']:
        if state['V']<state['q']:return None
        if row.close>=state['L_star'] and ratio>=state['L_star']:
            state['accepted']=True
            return None
        return 'acceptance_failure'
    if row.close<state['L_star']:return 'failure'
    if state['V']>=2.*state['q']:return 'volume_release'
    return None
