"""Strict completed-day indicators; admission once per original base phase."""
import numpy as np
import cel_sel39 as S39
import cel_sel22 as S22
import cel_sel40 as S40
episode_filter=S39.episode_filter
bar_weight_stats=S40.bar_weight_stats

def prices(c):
    c=np.asarray(c,float)
    if c.ndim!=1 or not (np.isfinite(c)&(c>0)).all():raise ValueError('quality41 invalid prices')
    return c

def validate_ohlc(db):
    o,h,l,c=(prices(getattr(db,k)) for k in ('o','h','l','c'))
    if not (o.shape==h.shape==l.shape==c.shape):raise ValueError('quality41 OHLC shape')
    if not ((l<=np.minimum(o,c))&(np.maximum(o,c)<=h)).all():raise ValueError('quality41 malformed OHLC')
    return o,h,l,c

def window(w):
    if type(w) is not int or w<=0:raise ValueError('quality41 window')

def rsi_wilder(c,w):
    c=prices(c);window(w);out=np.full(len(c),np.nan)
    if len(c)<=w:return out
    delta=np.diff(c);g=np.maximum(delta,0);d=np.maximum(-delta,0)
    gain,loss=float(g[:w].mean()),float(d[:w].mean())
    for i in range(w,len(c)):
        if i>w:gain,loss=((w-1)*gain+g[i-1])/w,((w-1)*loss+d[i-1])/w
        out[i]=50. if gain+loss==0 else 100*gain/(gain+loss)
    return out

def acceleration(c,w):
    c=prices(c);window(w);new=np.full(len(c),np.nan);old=new.copy()
    for i in range(2*w,len(c)):
        new[i]=c[i]/c[i-w]-1;old[i]=c[i-w]/c[i-2*w]-1
    return new,old,new-old

def mean_log_co(o,c,length):
    o,c=prices(o),prices(c);window(length)
    if o.shape!=c.shape:raise ValueError('quality41 O/C shape')
    move=np.log(c/o)
    if not np.isfinite(move).all():raise ValueError('quality41 nonfinite log C/O')
    out=np.full(len(c),np.nan)
    for i in range(length-1,len(c)):out[i]=move[i-length+1:i+1].mean()
    return out

def daily_flags(db,pt):
    o,h,l,c=validate_ohlc(db);kind,w,q=pt.q41_kind,pt.q41_x,pt.q41_y
    if kind=='rsi':
        value=rsi_wilder(c,w);known=np.isfinite(value);allowed=known&(value>=q)
    elif kind=='accel':
        new,old,value=acceleration(c,w);known=np.isfinite(value);allowed=known&(new>0)&(value>=q/100)
    elif kind=='ido':
        value=mean_log_co(o,c,w);known=np.isfinite(value);allowed=known&(value>=q/10000)
    else:raise ValueError('unknown41 quality')
    reason=np.where(~known,'history',np.where(allowed,'accepted','threshold'))
    return allowed,reason,value

def daily_for_market(mk,pt,t,cache=None):
    key=('quality41_daily',id(mk),t,pt.q41_kind,pt.q41_x,pt.q41_y)
    if cache is not None and key in cache:
        saved_market,result=cache[key]
        if saved_market is not mk:raise ValueError('quality41 cache market identity changed')
        return result
    result=daily_flags(mk.bars['D'][t],pt)
    if cache is not None:cache[key]=(mk,result)  # Keep the actual market alive; id reuse cannot alias.
    return result

def filter_states(mk,pt,base,cache=None):
    out={}
    for t,(b,m) in base.items():
        allowed,reasons,_=daily_for_market(mk,pt,t,cache)
        q,mult,_=episode_filter(b,m,mk.bars[pt.tf][t].day,mk.bars['D'][t].days,allowed,reasons)
        out[t]=(q,mult)
    return out

def diagnostics(mk,pt,cache=None):
    """Rejected original phases, before allocation, using unchanged bar lag."""
    import cel_metr as M
    result={}
    for t,(b,m) in S22.states22(mk,pt,cache).items():
        bars=mk.bars[pt.tf][t];db=mk.bars['D'][t]
        allowed,reasons,_=daily_for_market(mk,pt,t,cache)
        q,_,why=episode_filter(b,m,bars.day,db.days,allowed,reasons)
        starts=np.asarray(b,bool)&~np.r_[False,np.asarray(b,bool)[:-1]]
        removed=np.asarray(b,bool)&~q;sr=M.bar_series(bars,removed*np.asarray(m,float))
        years=bars.day.astype('datetime64[Y]').astype(int)+1970
        dyears=bars.days.astype('datetime64[Y]').astype(int)+1970;yy={}
        for year in range(2015,2022):
            entered=starts&(years==year);dm=dyears==year
            net=(sr['g_close']-sr['cost'])[dm];live=sr['pos'][dm]>0
            yy[str(year)]={'episodes':int(entered.sum()),'rejected':int((entered&~q).sum()),'blocked_days':int(live.sum()),
                          'blocked_positive_pct':float(100*np.mean(net[live]>0)) if live.any() else None,
                          'reasons':{r:int((entered&(why==r)).sum()) for r in ('history','invalid','threshold')}}
        result[t]=yy
    return {'episode_diagnostics':result,'attribution':'original rejected phases before allocation, unchanged bar lag',
            'time_proof':'indicator lookup strictly previous completed day; original accepted phase keeps multiplier and overnight P/G'}
