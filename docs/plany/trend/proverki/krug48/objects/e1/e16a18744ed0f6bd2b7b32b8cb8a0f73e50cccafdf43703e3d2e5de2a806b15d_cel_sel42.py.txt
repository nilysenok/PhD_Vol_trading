"""Closed-week structure, base-phase churn and close-only dip/reclaim."""
from types import SimpleNamespace
import numpy as np
import cel_sel41 as S41
import cel_sel22 as S22
episode_filter=S41.episode_filter
bar_weight_stats=S41.bar_weight_stats

def weekly_ohlc(days,o,h,l,c):
    o,h,l,c=S41.validate_ohlc(SimpleNamespace(o=o,h=h,l=l,c=c))
    days=np.asarray(days,dtype='datetime64[D]')
    if days.ndim!=1 or len(days)!=len(c) or np.isnat(days).any() or np.any(np.diff(days)<=np.timedelta64(0,'D')):raise ValueError('quality42 daily calendar')
    if not len(days):return {'sunday':days,'o':o,'h':h,'l':l,'c':c,'present':np.zeros(0,bool)}
    sunday=days+(6-(days.astype(np.int64)+3)%7).astype('timedelta64[D]')
    # Calendar intervals remain explicit even when no session was observed.
    labels=np.arange(sunday[0]+np.timedelta64(7,'D'),sunday[-1]+np.timedelta64(1,'D'),np.timedelta64(7,'D'))
    out={k:np.full(len(labels),np.nan) for k in ('o','h','l','c')};present=np.zeros(len(labels),bool)
    for i,label in enumerate(labels):
        ix=np.flatnonzero(sunday==label)
        if len(ix):
            present[i]=True;out['o'][i]=o[ix[0]];out['c'][i]=c[ix[-1]]
            out['h'][i]=h[ix].max();out['l'][i]=l[ix].min()
    return {'sunday':labels,**out,'present':present}

def weekly_admission(weeks,day,w,q):
    S41.window(w);day=np.datetime64(day,'D')
    if np.isnat(day):raise ValueError('quality42 signal date')
    all_labels=np.asarray(weeks['sunday'],dtype='datetime64[D]')
    if np.isnat(all_labels).any() or np.any(np.diff(all_labels)!=np.timedelta64(7,'D')):raise ValueError('quality42 weekly calendar gaps/order')
    end=int(np.searchsorted(weeks['sunday'],day,side='left'))-1
    if end<w:return False,'history',None
    sl=slice(end-w,end+1);labels=weeks['sunday'][sl]
    if len(labels)!=w+1 or not np.all(np.diff(labels)==np.timedelta64(7,'D')) or not weeks['present'][sl].all():return False,'history',None
    high,low=weeks['h'][sl],weeks['l'][sl]
    if not (np.isfinite(high)&np.isfinite(low)&(high>=low)).all():raise ValueError('quality42 malformed completed week')
    count=int(((high[1:]>high[:-1])&(low[1:]>low[:-1])).sum())
    accepted=100*count>=q*w
    return accepted,('accepted' if accepted else 'threshold'),count

def phase_counts(base,bar_days,day_dates):
    base=np.asarray(base,bool);bd=np.asarray(bar_days,dtype='datetime64[D]');dd=np.asarray(day_dates,dtype='datetime64[D]')
    if len(base)!=len(bd) or np.isnat(bd).any() or np.isnat(dd).any() or np.any(np.diff(dd)<=np.timedelta64(0,'D')):raise ValueError('quality42 churn calendar')
    ix=np.searchsorted(dd,bd)
    if np.any(ix>=len(dd)) or not np.array_equal(dd[ix],bd):raise ValueError('quality42 bar/day mismatch')
    starts=base&~np.r_[False,base[:-1]];counts=np.zeros(len(dd),dtype=np.int64)
    np.add.at(counts,ix,starts.astype(np.int64))
    return counts

def churn_flags(counts,w,k):
    counts=np.asarray(counts);S41.window(w)
    if counts.ndim!=1 or counts.dtype.kind not in 'iu' or (counts<0).any():raise ValueError('quality42 invalid phase counts')
    values=np.full(len(counts),np.nan)
    for i in range(w-1,len(counts)):values[i]=int(counts[i-w+1:i+1].sum())
    known=np.isfinite(values);allowed=known&(values<=k)
    return allowed,np.where(~known,'history',np.where(allowed,'accepted','threshold')),values

def retest(base,mult,close,session,timeout,pct):
    b=np.asarray(base,bool);m=np.asarray(mult,float);c=S41.prices(close);ss=np.asarray(session)
    if not (len(b)==len(m)==len(c)==len(ss)) or ss.ndim!=1 or ss.dtype.kind not in 'iu' or (ss<0).any() or (np.diff(ss)<0).any():raise ValueError('quality42 retest shape/session')
    S41.window(timeout)
    if not np.isfinite(pct) or not 0<pct<100:raise ValueError('quality42 retest pct')
    out=np.zeros(len(b),bool);why=np.full(len(b),'outside',dtype='<U10')
    accepted=blocked=dip=False;level=0.;start_session=0
    for i,on in enumerate(b):
        if not on:accepted=blocked=dip=False;continue
        if i==0 or not b[i-1]:
            accepted=blocked=dip=False;level=c[i];start_session=ss[i];why[i]='waiting';continue
        if accepted:out[i]=True;why[i]='accepted';continue
        if ss[i]-start_session>timeout:blocked=True
        if blocked:why[i]='timeout';continue
        earlier_dip=dip
        if c[i]<=level*(1-pct/100):dip=True
        if earlier_dip and c[i]>=level:accepted=True;out[i]=True;why[i]='accepted'
        else:why[i]='waiting'
    return out,m.copy(),why

def weekly_for_market(mk,t,cache=None):
    key=('quality42_weekly',id(mk),t)
    if cache is not None and key in cache:
        old,value=cache[key]
        if old is not mk:raise ValueError('quality42 market cache identity')
        return value
    d=mk.bars['D'][t];value=weekly_ohlc(d.days,d.o,d.h,d.l,d.c)
    if cache is not None:cache[key]=(mk,value)
    return value

def phase_result(mk,pt,t,b,m,cache=None):
    bars=mk.bars[pt.tf][t];db=mk.bars['D'][t]
    S41.validate_ohlc(db)
    if pt.q42_kind=='weekly':
        weeks=weekly_for_market(mk,t,cache);out=np.zeros(len(b),bool);why=np.full(len(b),'outside',dtype='<U10')
        accepted=False;reason='history'
        for i,on in enumerate(b):
            if on and (i==0 or not b[i-1]):accepted,reason,_=weekly_admission(weeks,bars.day[i],pt.q42_x,pt.q42_y)
            if on:out[i]=accepted;why[i]=reason
            else:accepted=False
        return out,np.asarray(m,float).copy(),why
    if pt.q42_kind=='churn':
        flags,reasons,_=churn_flags(phase_counts(b,bars.day,db.days),pt.q42_x,pt.q42_y)
        return episode_filter(b,m,bars.day,db.days,flags,reasons)
    if pt.q42_kind=='retest':
        S41.validate_ohlc(bars)
        return retest(b,m,bars.c,bars.didx,pt.q42_x,pt.q42_y)
    raise ValueError('unknown42 quality')

def filter_states(mk,pt,base,cache=None):
    return {t:phase_result(mk,pt,t,b,m,cache)[:2] for t,(b,m) in base.items()}

def diagnostics(mk,pt,cache=None):
    import cel_metr as M
    result={}
    for t,(b,m) in S22.states22(mk,pt,cache).items():
        bars=mk.bars[pt.tf][t];q,_,why=phase_result(mk,pt,t,b,m,cache)
        starts=np.asarray(b,bool)&~np.r_[False,np.asarray(b,bool)[:-1]]
        delayed=np.zeros(len(b),bool);rejected=starts&~q;waiting=np.zeros(len(b),bool)
        if pt.q42_kind=='retest':
            rejected[:]=False
            for start in np.flatnonzero(starts):
                off=np.flatnonzero(~np.asarray(b,bool)[start:]);end=start+int(off[0]) if len(off) else len(b)
                entered=np.flatnonzero(q[start:end])
                if len(entered):delayed[start]=entered[0]>0
                elif end<len(b) or (why[start:end]=='timeout').any():rejected[start]=True
                else:waiting[start]=True
        removed=np.asarray(b,bool)&~q;sr=M.bar_series(bars,removed*np.asarray(m,float))
        years=bars.day.astype('datetime64[Y]').astype(int)+1970;dyears=bars.days.astype('datetime64[Y]').astype(int)+1970;yy={}
        timeout_event=(why=='timeout')&~np.r_[False,why[:-1]=='timeout']
        for year in range(2015,2022):
            entered=starts&(years==year);dm=dyears==year;net=(sr['g_close']-sr['cost'])[dm];live=sr['pos'][dm]>0
            yy[str(year)]={'episodes':int(entered.sum()),'rejected':int((rejected&(years==year)).sum()),'delayed':int((delayed&(years==year)).sum()),'waiting':int((waiting&(years==year)).sum()),'timeouts':int((timeout_event&(years==year)).sum()),'blocked_days':int(live.sum()),
                          'blocked_positive_pct':float(100*np.mean(net[live]>0)) if live.any() else None,
                          'reasons':{r:int((entered&(why==r)).sum()) for r in ('history','invalid','threshold','waiting','timeout')}}
        result[t]=yy
    return {'episode_diagnostics':result,'attribution':'original removed or delayed phases before allocation, unchanged bar lag',
            'time_proof':'weekly Sunday strictly before signal day; churn previous completed sessions; retest close-only earlier dip before reclaim; original m retained'}
