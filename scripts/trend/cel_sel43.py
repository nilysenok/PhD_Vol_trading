"""Phase admission: common raw TR17, range overlap or latest close-high age."""
import numpy as np
import cel_sel41 as S41
import cel_sel22 as S22
import cel_ref43 as REF
episode_filter=S41.episode_filter
bar_weight_stats=S41.bar_weight_stats

def range_overlap(high,low,w):
    h,l=S41.prices(high),S41.prices(low);S41.window(w)
    if h.shape!=l.shape or (h<l).any():raise ValueError('quality43 invalid range')
    transition=np.full(len(h),np.nan);value=transition.copy()
    if len(h)>1:
        intersect=np.maximum(0,np.minimum(h[1:],h[:-1])-np.maximum(l[1:],l[:-1]))
        union=np.maximum(h[1:],h[:-1])-np.minimum(l[1:],l[:-1])
        ratio=np.ones(len(union));positive=union>0;ratio[positive]=intersect[positive]/union[positive]
        transition[1:]=ratio
    for i in range(w,len(h)):value[i]=transition[i-w+1:i+1].mean()
    return value

def latest_high_age(close,w):
    c=S41.prices(close);S41.window(w);value=np.full(len(c),np.nan)
    for i in range(w-1,len(c)):
        win=c[i-w+1:i+1];last=int(np.flatnonzero(win==win.max())[-1]);value[i]=w-1-last
    return value

def features(mk,pt,t):
    if pt.q43_kind=='tr':
        ref=REF.reference_of(mk);allow,reasons,values=REF.excess_flags(ref,pt.q43_x,pt.q43_y)
        return ref.days,allow,reasons,values
    db=mk.bars['D'][t];o,h,l,c=S41.validate_ohlc(db)
    if pt.q43_kind=='overlap':value=range_overlap(h,l,pt.q43_x);threshold=pt.q43_y/100
    elif pt.q43_kind=='age':value=latest_high_age(c,pt.q43_x);threshold=pt.q43_y
    else:raise ValueError('unknown43 quality')
    known=np.isfinite(value);allow=known&(value<=threshold)
    return db.days,allow,np.where(~known,'history',np.where(allow,'accepted','threshold')),value

def phase_result(mk,pt,t,b,m):
    dates,allow,reasons,_=features(mk,pt,t)
    return episode_filter(b,m,mk.bars[pt.tf][t].day,dates,allow,reasons)

def filter_states(mk,pt,base,cache=None):
    return {t:phase_result(mk,pt,t,b,m)[:2] for t,(b,m) in base.items()}

def diagnostics(mk,pt,cache=None):
    import cel_metr as M
    result={}
    for t,(b,m) in S22.states22(mk,pt,cache).items():
        bars=mk.bars[pt.tf][t];q,_,why=phase_result(mk,pt,t,b,m)
        starts=np.asarray(b,bool)&~np.r_[False,np.asarray(b,bool)[:-1]]
        removed=np.asarray(b,bool)&~q;sr=M.bar_series(bars,removed*np.asarray(m,float))
        years=bars.day.astype('datetime64[Y]').astype(int)+1970;dyears=bars.days.astype('datetime64[Y]').astype(int)+1970;yy={}
        for year in range(2015,2022):
            entered=starts&(years==year);dm=dyears==year;net=(sr['g_close']-sr['cost'])[dm];live=sr['pos'][dm]>0
            yy[str(year)]={'episodes':int(entered.sum()),'rejected':int((entered&~q).sum()),'delayed':0,'waiting':0,'timeouts':0,'blocked_days':int(live.sum()),
                          'blocked_positive_pct':float(100*np.mean(net[live]>0)) if live.any() else None,
                          'reasons':{r:int((entered&(why==r)).sum()) for r in ('history','invalid','threshold','quotes','rate')}}
        result[t]=yy
    reference=REF.reference_of(mk) if pt.q43_kind=='tr' else None
    return {'episode_diagnostics':result,'attribution':'original rejected phases before allocation, unchanged bar lag',
            'time_proof':'strictly completed global TR interval or own daily candle; original multiplier/overnight P/G unchanged',
            'reference43_provenance':reference.provenance if reference is not None else {},
            'reference43_invalid_intervals':int((~reference.valid[1:]).sum()) if reference is not None else 0}
