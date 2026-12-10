"""C102 closed-bar lifecycle research. Pure OHLCV input; no file access.

position[i] is the contract fraction from open i. Every non-cap decision
executes at next existing open; entry/addition also require same signal day.
"""
import numpy as np
import pandas as pd

NAMES = ('S5-1','S5-2','S5-3','S6-1','S6-2','S6-3')
CENTRES = dict(zip(NAMES,(1.,1.,1.,1.,.10,.10)))


def context(bars):
    b = bars.copy().reset_index(drop=True)
    b['vremya'] = pd.to_datetime(b.vremya)
    if b.vremya.duplicated().any() or not b.vremya.is_monotonic_increasing:
        raise ValueError('Bars must be sorted and unique')
    b['den'] = b.vremya.dt.normalize()
    b['vplus'] = b.volume.clip(lower=0)
    d = b.groupby('den').agg(high=('high','max'),low=('low','min'),
        close=('close','last'),volume=('vplus','sum'))
    previous = d.close.shift()
    tr = pd.concat([d.high-d.low,(d.high-previous).abs(),
        (d.low-previous).abs()],axis=1).max(axis=1).where(previous.notna())
    h,l,c = d.high.shift(),d.low.shift(),previous
    pivot = (h+l+c)/3
    d['R1'],d['S1'] = 2*pivot-l,2*pivot-h
    d['atr20'] = tr.rolling(20,min_periods=20).mean().shift()
    d['vol20'] = d.volume.rolling(20,min_periods=20).median().shift()
    return b,d


def calendar_cap(entry):
    day,n = pd.Timestamp(entry).normalize(),0
    while n < 6:
        day += pd.Timedelta(days=1)
        n += int(day.weekday()<5)
    return day+pd.Timedelta(hours=10)


def fresh_day():
    return dict(used=False,sv=0.,sp=0.,count=0,previous_v=np.nan,
        previous_c=np.nan,minimum=np.inf)


def observe(st,p,v):
    """Positive volume only; callers retain the immediately previous bar."""
    st['sv'] += v
    st['sp'] += p*v
    st['count'] += 1
    value = st['sp']/st['sv']
    st['minimum'] = min(st['minimum'],value)
    return value


def initial_event(name,c,r,daily,anchor,value):
    if name == 'S5-1':
        return c <= daily['S1']+2*(daily['R1']-daily['S1'])/3
    if name == 'S6-2':
        return (anchor['count']>=7 and
            value-anchor['minimum'] >= r*daily['atr20'])
    if name.startswith('S5'):
        return anchor['previous_c']<=daily['R1']<c
    return (anchor['count']>=7 and anchor['previous_c']<=anchor['previous_v']
        and c>value)


def freeze(name,r,d,anchor,value):
    width = (d['R1']-d['S1'])/3
    return dict(a=d['atr20'],q=r*d['vol20'],z=d['R1'],
        grid_z=d['S1']+2*width,h=r*width,j=0.,budget=0.,
        sv=anchor['sv'],sp=anchor['sp'],maximum=value,
        block_v=0.,block_p=0.,previous_block=np.nan)


def next_target(name,r,s,x,c,p,v):
    if name == 'S5-1':
        k = int(round(3*x))
        if c>=s['grid_z']-(k-2)*s['h']:
            return (k-1)/3,'grid_sell'
        if k<3 and c<=s['grid_z']-k*s['h']:
            return (k+1)/3,'grid_add'
    elif name in ('S5-2','S6-1'):
        s['j'] += v
        target = max(0.,1-s['j']/s['q']) if name=='S6-1' else float(s['j']<s['q'])
        return min(x,target),'volume'
    elif name == 'S5-3':
        s['budget'] += min(1.,max(0.,(s['z']-c)/s['a']))
        if s['budget']>=r:
            return 0.,'budget'
    elif name == 'S6-2':
        s['sv'] += v
        s['sp'] += p*v
        value = s['sp']/s['sv']
        s['maximum'] = max(s['maximum'],value)
        if s['maximum']-value>=r*s['a']:
            return 0.,'anchor_turn'
    else:
        s['block_v'] += v
        s['block_p'] += p*v
        if s['block_v']>=s['q']:
            value = s['block_p']/s['block_v']
            lower = value<s['previous_block']
            s['previous_block'],s['block_v'],s['block_p'] = value,0.,0.
            if lower:
                return 0.,'generation'
    return x,''


def fill(st,pending,i,t,day,ban,ledger,campaigns):
    """Cap overrides all pending orders, including buys and partial sales."""
    target,signal,reason = st['x'],i-1,''
    if st['x']>0 and t>=st['cap']:
        target,signal,reason = 0.,-1,'cap'
    elif pending is not None:
        target,signal,reason,frozen = pending
        if target>st['x'] and (ban or day!=st['signal_day']):
            target = st['x']
        if st['x']==0 and target>0:
            st['campaign'] += 1
            st['s'],st['cap'] = frozen,calendar_cap(t)
            campaigns.append(dict(campaign=st['campaign'],entry_bar=i,
                entry=t,cap=st['cap'],parameters=frozen.copy()))
    old = st['x']
    if target!=old:
        ledger.append(dict(bar=i,signal_bar=signal,timestamp=t,old_x=old,
            x=target,delta_x=target-old,fee=.0005*abs(target-old),
            reason=reason,campaign=st['campaign'],cap=st['cap']))
        st['x'] = target
        if target==0:
            st['closed_day'] = day


def decide(st,anchor,daily,name,r,i,t,c,p,v):
    """Observe quota even during a campaign; positive-volume events only."""
    value = observe(anchor,p,v)
    ready = np.isfinite(daily['atr20']) and daily['atr20']>0
    ready &= np.isfinite(daily['vol20']) and daily['vol20']>0
    event = ready and initial_event(name,c,r,daily,anchor,value)
    first = event and not anchor['used']
    if event:
        anchor['used'] = True
    pending = None
    if st['x']>0:
        target,reason = next_target(name,r,st['s'],st['x'],c,p,v)
        if target!=st['x']:
            pending = (target,i,reason,None)
    elif first and st['closed_day']!=t.normalize():
        frozen = freeze(name,r,daily,anchor,value)
        if name!='S5-1' or frozen['h']>0:
            pending = (1/3 if name=='S5-1' else 1.,i,'entry',frozen)
    anchor['previous_v'] = value
    anchor['previous_c'] = c
    if pending and pending[0]>st['x']:
        if not 660<=t.hour*60+t.minute<=1070:
            pending = None
        else:
            st['signal_day'] = t.normalize()
    return pending


def simulate(bars,name,parameter=None):
    if name not in NAMES:
        raise ValueError(name)
    r = CENTRES[name] if parameter is None else parameter
    b,d = context(bars)
    position,ledger,campaigns = np.zeros(len(b)),[],[]
    st = dict(x=0.,cap=None,s=None,campaign=0,closed_day=None,signal_day=None)
    current_day,pending,anchor = None,None,fresh_day()
    ban = b.get('zapret_div',pd.Series(False,index=b.index)).to_numpy(bool)
    columns = b[['vremya','den','close','high','low','vplus']]
    for i,(t,day,c,h,l,v) in enumerate(columns.itertuples(index=False,name=None)):
        if day!=current_day:
            current_day,anchor = day,fresh_day()
            daily = d.loc[day]
        fill(st,pending,i,t,day,ban[i],ledger,campaigns)
        pending = None
        position[i] = st['x']
        if v>0:
            pending = decide(st,anchor,daily,name,r,i,t,c,(h+l+c)/3,v)
        else:
            anchor['previous_c'] = c
            anchor['previous_v'] = anchor['sp']/anchor['sv'] if anchor['sv'] else np.nan
    keys = ['bar','signal_bar','timestamp','old_x','x','delta_x','fee','reason','campaign','cap']
    return dict(position=position,ledger=pd.DataFrame(ledger,columns=keys),campaigns=campaigns)
