"""Daily indicators lagged at original base-episode inception; no new cache."""
import numpy as np
import cel_sel22 as S22
import cel_dannye as D

def tr_dm(h,l,c):
    h,l,c=map(lambda a:np.asarray(a,float),(h,l,c))
    tr=np.full(len(c),np.nan); plus=tr.copy();minus=tr.copy()
    for i in range(1,len(c)):
        if not np.isfinite([h[i],l[i],c[i],h[i-1],l[i-1],c[i-1]]).all() or h[i]<l[i]: continue
        tr[i]=max(h[i]-l[i],abs(h[i]-c[i-1]),abs(l[i]-c[i-1]))
        u,d=h[i]-h[i-1],l[i-1]-l[i]
        plus[i]=u if u>d and u>0 else 0.
        minus[i]=d if d>u and d>0 else 0.
    return tr,plus,minus

def wilder(x,w,start=1):
    x=np.asarray(x,float);out=np.full(len(x),np.nan);first=start+w-1
    if first<len(x):
        out[first]=np.mean(x[start:first+1])
        for i in range(first+1,len(x)): out[i]=((w-1)*out[i-1]+x[i])/w
    return out

def adx(h,l,c,w):
    tr,p,m=tr_dm(h,l,c)
    a,b,d=wilder(tr,w),wilder(p,w),wilder(m,w)
    pos=np.divide(100*b,a,out=np.zeros(len(a)),where=a!=0)
    neg=np.divide(100*d,a,out=np.zeros(len(a)),where=a!=0)
    dx=np.divide(100*abs(pos-neg),pos+neg,out=np.zeros(len(a)),where=(pos+neg)!=0)
    dx[~np.isfinite(a+b+d)]=np.nan
    return wilder(dx,w,start=w)

def ema20(c):
    c=np.asarray(c,float);out=np.full(len(c),np.nan)
    if len(c)>=20:
        out[19]=np.mean(c[:20])
        for i in range(20,len(c)): out[i]=(2*c[i]+19*out[i-1])/21
    return out

def ema_distance(h,l,c,w):
    atr=wilder(tr_dm(h,l,c)[0],w)
    return np.divide(np.asarray(c)-ema20(c),atr,out=np.full(len(c),np.nan),where=np.isfinite(atr)&(atr>0))

def close_location(h,l,c,window):
    """Mean of last L completed daily close-locations; no clipping/fill."""
    h,l,c=map(lambda a:np.asarray(a,float),(h,l,c))
    daily=np.full(len(c),np.nan);out=daily.copy()
    valid=np.isfinite(h)&np.isfinite(l)&np.isfinite(c)&(h>=l)&(c>=l)&(c<=h)
    if not valid.all(): raise ValueError('CLV invalid OHLC: '+str(np.flatnonzero(~valid)[:8].tolist()))
    if type(window) is not int or window<=0: raise ValueError('CLV window must be positive integer')
    positive=valid&(h>l);flat=valid&(h==l)
    daily[positive]=(c[positive]-l[positive])/(h[positive]-l[positive])
    daily[flat]=.5
    if not (np.isfinite(daily)&(daily>=0)&(daily<=1)).all():
        raise ValueError('CLV nonfinite arithmetic/range: no clamp allowed')
    for i in range(window-1,len(c)):
        part=daily[i-window+1:i+1]
        if np.isfinite(part).all(): out[i]=part.mean()
    return out

def indicator(b,pt):
    k,w=pt.quality_kind,pt.quality_window
    if k=='adx': return adx(b.h,b.l,b.c,w),2*w-1
    if k=='ema': return ema_distance(b.h,b.l,b.c,w),max(19,w)
    if k=='clv': return close_location(b.h,b.l,b.c,w),w-1
    raise ValueError(k)

def admission_days(b,pt):
    values,first=indicator(b,pt)
    reasons=np.where(np.arange(len(values))<first,'history','invalid').astype('<U10')
    valid=np.isfinite(values)
    threshold=pt.quality_level/(10 if pt.quality_kind=='ema' else 100 if pt.quality_kind=='clv' else 1)
    accepted=valid&((values<=threshold) if pt.quality_kind=='ema' else (values>=threshold))
    reasons[valid]='threshold';reasons[accepted]='accepted'
    return accepted,reasons,values

def episode_filter(base,mult,bar_days,day_dates,allowed,reasons):
    base=np.asarray(base,bool);mult=np.asarray(mult,float)
    out=np.zeros(len(base),bool);why=np.full(len(base),'outside',dtype='<U10')
    accepted=False;reason='history'
    for i,on in enumerate(base):
        if on and (i==0 or not base[i-1]):
            d=int(np.searchsorted(day_dates,bar_days[i],side='left'))-1
            accepted=bool(d>=0 and allowed[d])
            reason=str(reasons[d]) if d>=0 else 'history'
        if on: out[i]=accepted;why[i]=reason
        else: accepted=False
    return out,mult.copy(),why

def filter_states(mk,pt,base):
    """Base is obtained before allocation. Passing phases retain original m."""
    out={}
    for t,(b,m) in base.items():
        daily=mk.bars['D'][t];allow,reasons,_=admission_days(daily,pt)
        q,mult,_=episode_filter(b,m,mk.bars[pt.tf][t].day,daily.days,allow,reasons)
        out[t]=(q,mult)
    return out

def diagnostics(mk,pt,cache=None):
    """Ex-post attribution only; group decision is fixed causally at phase start."""
    import cel_metr as M
    out={};base=S22.states22(mk,pt,cache)
    for t,(b,m) in base.items():
        daily=mk.bars['D'][t];bars=mk.bars[pt.tf][t]
        allow,reasons,_=admission_days(daily,pt)
        q,_,why=episode_filter(b,m,bars.day,daily.days,allow,reasons)
        starts=np.asarray(b,bool)&~np.r_[False,np.asarray(b,bool)[:-1]]
        removed=np.asarray(b,bool)&~q
        # Execute removed base exposure through the unchanged bar engine.
        sr=M.bar_series(bars,removed*np.asarray(m,float))
        years=bars.day.astype('datetime64[Y]').astype(int)+1970
        dyears=bars.days.astype('datetime64[Y]').astype(int)+1970
        yy={}
        for year in range(2015,2022):
            bm=years==year;dm=dyears==year
            entered=starts&bm
            net=(sr['g_close']-sr['cost'])[dm];live=sr['pos'][dm]>0
            yy[str(year)]={'episodes':int(entered.sum()),'rejected':int((entered&~q).sum()),
                           'blocked_days':int(live.sum()),'blocked_positive_pct':float(100*np.mean(net[live]>0)) if live.any() else None,
                           'reasons':{r:int((entered&(why==r)).sum()) for r in ('history','invalid','threshold')}}
        out[t]=yy
    return {'episode_diagnostics':out,'attribution':'removed base phases before allocation, executed with unchanged bar lag'}
