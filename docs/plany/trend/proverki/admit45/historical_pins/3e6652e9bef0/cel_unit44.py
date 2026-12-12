"""44.1: causal known-unit validity; no price correction, file reads or trade engine."""
import numpy as np
import cel_dannye as D

VERSION='44.1-pairwise-used-scalar-v1'
BOUNDARIES={'IRAO':np.datetime64('2015-01-20','D')}

class UnitPricingError(ValueError):
    pass

def pair_ok(ticker,left_dates,right_dates,decision_day,include_current=False):
    left,right,decision=np.broadcast_arrays(np.asarray(left_dates,dtype='datetime64[D]'),np.asarray(right_dates,dtype='datetime64[D]'),np.asarray(decision_day,dtype='datetime64[D]'))
    if np.isnat(left).any() or np.isnat(right).any() or np.isnat(decision).any():raise ValueError('unit44 missing endpoint/decision date')
    if ((left>decision)|(right>decision)).any() or (not include_current and ((left==decision)|(right==decision)).any()):raise ValueError('unit44 endpoint not yet available')
    boundary=BOUNDARIES.get(ticker)
    if boundary is None:return np.ones(left.shape,bool)
    visible=boundary<=decision if include_current else boundary<decision
    return ~visible|((left<boundary)==(right<boundary))

def level_ok(ticker,days,i,width,f):
    # Missing ordinary history is not a new unit-invalid percentile criterion.
    if i<width-1:return True
    return bool(pair_ok(ticker,days[i-width+1],days[i],f))

def review_quality44(mk,pt,f,old_wp_series):
    level=np.ones(len(D.TICKERS),bool);scalar=level.copy()
    for j,ticker in enumerate(D.TICKERS):
        if ticker not in BOUNDARIES or ticker not in mk.bars['D']:continue
        days=np.asarray(mk.bars['D'][ticker].days,dtype='datetime64[D]')
        if np.isnat(days).any() or np.any(np.diff(days)<=np.timedelta64(0,'D')):raise ValueError('unit44 own dates must be unique/ordered')
        i=int(np.searchsorted(days,np.datetime64(f,'D'),side='left'))-1
        rank=pt.q44_y if pt.q44_kind=='rank' else 63
        level[j]=all(level_ok(ticker,days,i,w,f) for w in (126,64,rank+1))
        if ticker not in old_wp_series:continue
        wd,long,_=old_wp_series[ticker];wd=np.asarray(wd,dtype='datetime64[D]');long=np.asarray(long,bool)
        if not np.array_equal(wd,days) or long.shape!=days.shape:raise ValueError('unit44 old WPA dates/mask mismatch')
        if getattr(pt,'wp_win',0)!=504:raise ValueError('unit44 requires unchanged C02 WPA504')
        lo=max(0,i-504+1);selected=np.flatnonzero(long[lo:i+1])+lo
        if len(selected)<20:continue  # Old WPA is undefined; do not change pct terms.
        if (selected==0).any():raise ValueError('unit44 old WPA selected return without previous close')
        scalar[j]=bool(np.all(pair_ok(ticker,days[selected-1],days[selected],f)))
    return {'level':level,'scalar':scalar,'ok':level&scalar}

def level_mask44(mk,pt,f):
    return review_quality44(mk,pt,f,{})['level']

def wp_mask44(mk,pt,f,old_series):
    return review_quality44(mk,pt,f,old_series)['scalar']

def phase_units44(base,bar_days,ticker):
    base=np.asarray(base,bool);days=np.asarray(bar_days,dtype='datetime64[D]')
    if base.shape!=days.shape or np.isnat(days).any() or np.any(np.diff(days)<np.timedelta64(0,'D')):raise ValueError('unit44 phase dates/order')
    out=np.ones(len(base),bool);start=None
    for i,on in enumerate(base):
        if not on:start=None;continue
        if start is None:start=days[i]
        out[i]=bool(pair_ok(ticker,start,days[i],days[i],True))
    return out

def return_pairs44(ticker,days):
    days=np.asarray(days,dtype='datetime64[D]')
    if np.isnat(days).any() or np.any(np.diff(days)<=np.timedelta64(0,'D')):raise ValueError('unit44 return dates/order')
    return pair_ok(ticker,days[:-1],days[1:],days[1:],True)

def effective44(bars,s):
    days=np.asarray(bars.day,dtype='datetime64[D]');s=np.asarray(s,float)
    if s.ndim!=1 or s.shape!=days.shape or not np.isfinite(s).all():raise ValueError('unit44 position shape/nonfinite')
    cm=getattr(bars,'cm',None)
    if cm is not None:
        cm=np.asarray(cm,float)
        if cm.shape!=s.shape or not np.isfinite(cm).all():raise ValueError('unit44 cm shape/nonfinite')
        s=s*cm
    p=np.zeros(len(s));pp=p.copy();p[1:]=s[:-1];pp[2:]=s[:-2]
    xc=getattr(bars,'xc',None)
    if xc is not None:
        xc=np.asarray(xc,float)
        if xc.shape!=s.shape or not np.isfinite(xc).all():raise ValueError('unit44 xc shape/nonfinite')
        pp[1:]*=1-xc[:-1]
    return s,p,pp

def cash_issues44(bars,s,ticker):
    days=np.asarray(bars.day,dtype='datetime64[D]')
    if np.isnat(days).any() or np.any(np.diff(days)<np.timedelta64(0,'D')):raise ValueError('unit44 cash dates/order')
    _,p,pp=effective44(bars,s)
    rc=np.asarray(bars.c if getattr(bars,'rc',None) is None else bars.rc,float)
    ro=np.asarray(bars.o if getattr(bars,'ro',None) is None else bars.ro,float)
    if rc.shape!=p.shape or ro.shape!=p.shape or not (np.isfinite(rc)&np.isfinite(ro)&(rc>0)&(ro>0)).all():raise ValueError('unit44 invalid raw cash endpoints')
    cross=np.zeros(len(days),bool)
    if len(days)>1:cross[1:]=~pair_ok(ticker,days[:-1],days[1:],days[1:],True)
    intra=~pair_ok(ticker,days,days,days,True)
    issues=[]
    for leg,mask,exposure in (('close',cross&(p!=0),p),('next_gap',cross&(pp!=0),pp),('next_intrabar',intra&(p!=0),p)):
        for i in np.flatnonzero(mask):issues.append({'ticker':ticker,'leg':leg,'bar_index':int(i),'day':str(days[i]),'left_day':str(days[i if leg=='next_intrabar' else i-1]),'right_day':str(days[i]),'exposure':float(exposure[i]),'reason':'unit-incomparable held raw endpoints'})
    return issues

def assert_cash44(bars,s,ticker):
    issues=cash_issues44(bars,s,ticker)
    if issues:raise UnitPricingError('unit44 unpriceable actual carry: '+str(issues))

def structural_days44(bars,s):
    _,p,_=effective44(bars,s)
    count=np.bincount(bars.didx,minlength=len(bars.days))
    if (count==0).any():raise ValueError('unit44 structural day without own bars')
    return np.bincount(bars.didx,weights=p,minlength=len(bars.days))/count
