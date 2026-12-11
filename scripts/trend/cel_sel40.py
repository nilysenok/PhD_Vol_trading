"""Phase admission: past SMA or current observed H1 open / previous ATR."""
import hashlib
import numpy as np
import cel_sel39 as S39
import cel_sel22 as S22
episode_filter=S39.episode_filter

def sma_rising(c,w,k):
    c=np.asarray(c,float);allowed=np.zeros(len(c),bool)
    reasons=np.full(len(c),'history',dtype='<U10')
    means=np.full((len(c),2),np.nan)
    for i in range(w+k-1,len(c)):
        history=c[i-w-k+1:i+1]
        if not np.isfinite(history).all():reasons[i]='invalid';continue
        now,old=c[i-w+1:i+1].mean(),c[i-k-w+1:i-k+1].mean()
        means[i]=now,old
        allowed[i]=c[i]>now and now>old
        reasons[i]='accepted' if allowed[i] else 'threshold'
    return allowed,reasons,means

def gap_flag(open_value,previous_close,previous_atr,z,open_ts,available_ts):
    if open_ts is None or available_ts is None:raise ValueError('gap40 clock absent')
    ot,at=np.datetime64(open_ts,'ns'),np.datetime64(available_ts,'ns')
    if np.isnat(ot) or np.isnat(at) or ot>at:raise ValueError('gap40 open not proven available')
    if any(v is None for v in (open_value,previous_close,previous_atr)):return False,'invalid'
    if not np.isfinite([open_value,previous_close,previous_atr,z]).all() or previous_atr<=0:return False,'invalid'
    return ((open_value-previous_close)/previous_atr<=z),('accepted' if (open_value-previous_close)/previous_atr<=z else 'threshold')

def timing_for_bar(mk,t,bar):
    clock=(mk.ref or {}).get('time40',{}).get(t)
    needed=('h1_ts','h1_day','h4_members','signal_first_ts','signal_last_ts','source_ts_sha256')
    if clock is None or any(k not in clock for k in needed):raise ValueError('gap40 actual provenance mapping absent')
    h1,b4=mk.bars['H1'][t],mk.bars['H4'][t]
    ts=np.asarray(clock['h1_ts']);days=ts.astype('datetime64[D]')
    if ts.ndim!=1 or ts.dtype!=np.dtype('datetime64[ns]') or np.isnat(ts).any() or len(ts)!=len(h1.o):raise ValueError('gap40 timestamp representation changed')
    if hashlib.sha256(ts.tobytes()).hexdigest()!=clock['source_ts_sha256']:raise ValueError('gap40 source timestamp checksum mismatch')
    if not np.array_equal(days,h1.day) or not np.array_equal(days,clock['h1_day']):raise ValueError('gap40 source calendar changed')
    if any(len(clock[k])!=len(b4.day) for k in ('h4_members','signal_first_ts','signal_last_ts')):raise ValueError('gap40 group mapping incomplete')
    day=b4.day[bar];first=int(np.searchsorted(days,day,'left'));end=int(np.searchsorted(days,day,'right'))
    if first==end:raise ValueError('gap40 H4 without source H1')
    ordinal=int((b4.day[:bar]==day).sum())
    expected=np.arange(first+4*ordinal,min(first+4*(ordinal+1),end))
    members=np.asarray(clock['h4_members'][bar])
    if members.ndim!=1 or members.dtype.kind not in 'iu':raise ValueError('gap40 membership index type changed')
    if not len(expected) or not np.array_equal(members,expected):raise ValueError('gap40 membership changed')
    if np.any(np.diff(ts[:members[-1]+1])<=np.timedelta64(0,'ns')):raise ValueError('gap40 source order ambiguous')
    first_ts,last_ts=ts[members[0]],ts[members[-1]]
    if first_ts!=clock['signal_first_ts'][bar] or last_ts!=clock['signal_last_ts'][bar]:raise ValueError('gap40 component time changed')
    if not ts[first]<=first_ts<=last_ts:raise ValueError('gap40 open after completed-group provenance')
    return first,ts[first],first_ts,last_ts

def gap_for_bar(mk,pt,t,bar):
    j,open_ts,first_ts,last_ts=timing_for_bar(mk,t,bar)
    db=mk.bars['D'][t];day=mk.bars[pt.tf][t].day[bar]
    i=int(np.searchsorted(db.days,day,'left'))-1
    if i<pt.q40_x:return False,'history'
    # Slices end before the current day: its H/L/C are never inputs here.
    h,l,c=(np.asarray(getattr(db,k)[:i+1],float) for k in ('h','l','c'))
    if not (np.isfinite(h)&np.isfinite(l)&np.isfinite(c)&(h>=l)&(c>=l)&(c<=h)).all():raise ValueError('gap40 invalid completed OHLC')
    atr=S39.wilder(S39.tr_dm(h,l,c)[0],pt.q40_x)[i]
    opening=mk.bars['H1'][t].o[j]
    if not np.isfinite(opening):raise ValueError('gap40 invalid observed H1 open')
    return gap_flag(opening,c[i],atr,pt.q40_y/100,open_ts,first_ts)

def filter_states(mk,pt,base):
    if pt.q40_kind=='rank':return base
    out={}
    for t,(b,m) in base.items():
        db=mk.bars['D'][t];bars=mk.bars[pt.tf][t]
        if pt.q40_kind=='sma':
            allowed,reasons,_=sma_rising(db.c,pt.q40_x,pt.q40_y)
            q,mult,_=episode_filter(b,m,bars.day,db.days,allowed,reasons)
        elif pt.q40_kind=='gap':
            q=np.zeros(len(b),bool);accepted=False
            for i,on in enumerate(b):
                if on and (i==0 or not b[i-1]):accepted,_=gap_for_bar(mk,pt,t,i)
                q[i]=bool(on and accepted)
                if not on:accepted=False
            mult=np.asarray(m,float).copy()
        else:raise ValueError('unknown40 quality')
        out[t]=(q,mult)
    return out

def diagnostics(mk,pt,cache=None):
    """Ex-post attribution of rejected original phases, not allocation PnL."""
    import cel_metr as M
    result={}
    for t,(b,m) in S22.states22(mk,pt,cache).items():
        db=mk.bars['D'][t];bars=mk.bars[pt.tf][t]
        if pt.q40_kind=='sma':
            allowed,reasons,_=sma_rising(db.c,pt.q40_x,pt.q40_y)
            q,_,why=episode_filter(b,m,bars.day,db.days,allowed,reasons)
        elif pt.q40_kind=='gap':
            q=np.zeros(len(b),bool);why=np.full(len(b),'outside',dtype='<U10');accepted=False;reason='history'
            for i,on in enumerate(b):
                if on and (i==0 or not b[i-1]):accepted,reason=gap_for_bar(mk,pt,t,i)
                if on:q[i]=accepted;why[i]=reason
                else:accepted=False
        else:q=np.asarray(b,bool);why=np.where(q,'accepted','outside')
        starts=np.asarray(b,bool)&~np.r_[False,np.asarray(b,bool)[:-1]]
        removed=np.asarray(b,bool)&~q
        sr=M.bar_series(bars,removed*np.asarray(m,float))
        years=bars.day.astype('datetime64[Y]').astype(int)+1970
        dyears=bars.days.astype('datetime64[Y]').astype(int)+1970
        yy={}
        for year in range(2015,2022):
            entered=starts&(years==year);dm=dyears==year
            net=(sr['g_close']-sr['cost'])[dm];live=sr['pos'][dm]>0
            yy[str(year)]={'episodes':int(entered.sum()),'rejected':int((entered&~q).sum()),'blocked_days':int(live.sum()),
                           'blocked_positive_pct':float(100*np.mean(net[live]>0)) if live.any() else None,
                           'reasons':{r:int((entered&(why==r)).sum()) for r in ('history','invalid','threshold')}}
        result[t]=yy
    return {'episode_diagnostics':result,'attribution':'original rejected phases before allocation, unchanged bar lag',
            'time_proof':'actual first H1 day open before first included H1 of completed signal group; exact external close not measured' if pt.q40_kind=='gap' else 'daily indicators strictly before phase day'}

def bar_weight_stats(mk,pt,cache=None):
    import cel_sel25 as A
    import cel_sel12 as W
    import cel_metr as M
    _,_,_,held,mul=A.held_grid25(mk,pt,cache)
    p=W.hold_weight(held.sum(axis=1),pt.wm,pt.o('top'))[:,None]*held*mul
    W.check_leverage(p)
    return {'actual_bar_weight_max':float(abs(p).max()/M.NT) if p.size else 0.,
            'actual_bar_weight_sum_max':float(abs(p).sum(axis=1).max()/M.NT) if p.size else 0.}
