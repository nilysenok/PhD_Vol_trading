"""C02 unchanged WPA shadow; independent rank or filters before monthly seats."""
import numpy as np
import cel_dannye as D
import cel_sel4 as S4
import cel_sel20 as S20
import cel_sel22 as S22
import cel_sel24 as S24
import cel_sel37 as S37
import cel_sel41 as S41
import cel_grid44 as G
import cel_unit44 as U
bar_weight_stats=S41.bar_weight_stats

def shadow_descriptor(pt=None):return G.BASE
def wp_series44(mk,pt,cache=None):return S37.wp_series(mk,shadow_descriptor(pt),cache)

def validate_bars(b):
    out=S41.validate_ohlc(b)
    days=np.asarray(b.day,dtype='datetime64[D]')
    if len(days)!=len(out[-1]) or np.isnat(days).any() or np.any(np.diff(days)<np.timedelta64(0,'D')):raise ValueError('quality44 bar calendar/order')
    return out

def scores44(mk,pt,f,unit_level=None):
    if pt.q44_kind not in ('rank','giveback','tail'):raise ValueError('quality44 rank parameters')
    for db in mk.bars['D'].values():validate_bars(db)
    valid=U.review_quality44(mk,pt,f,{})['level'] if unit_level is None else np.asarray(unit_level,bool)
    if valid.shape!=(len(D.TICKERS),):raise ValueError('quality44 level-mask shape')
    high=S24.hh_scores(mk,f,126);momentum=S4.mom_scores(mk,f,pt.q44_y if pt.q44_kind=='rank' else 63)
    return S20.mean_places(np.where(valid,high,-np.inf),np.where(valid,momentum,-np.inf))

def giveback_phase(base,mult,close,arm_pct,retain_pct,unit_ok=None):
    if arm_pct not in (2,4) or retain_pct not in (50,75):raise ValueError('quality44 giveback parameters')
    close=S41.prices(close);base=np.asarray(base,bool);mult=np.asarray(mult,float)
    if base.shape!=close.shape or mult.shape!=close.shape or not np.isfinite(mult).all():raise ValueError('quality44 phase shape/multiplier')
    unit_ok=np.ones(len(base),bool) if unit_ok is None else np.asarray(unit_ok,bool)
    if unit_ok.shape!=base.shape:raise ValueError('quality44 phase-unit shape')
    out=np.zeros(len(base),bool);why=np.full(len(base),'base_off',dtype='<U12')
    blocked=armed=False;f=peak=0.;armed_at=-1
    for i,on in enumerate(base):
        if not on:blocked=armed=False;continue
        if i==0 or not base[i-1]:f=peak=close[i];blocked=armed=False;armed_at=-1
        if not unit_ok[i]:why[i]='unit';continue
        peak=max(peak,close[i])
        if not armed and peak/f-1>=arm_pct/100:armed=True;armed_at=i
        if armed and i>armed_at and close[i]<=f+(retain_pct/100)*(peak-f):blocked=True
        out[i]=not blocked;why[i]='giveback' if blocked else 'accepted'
    return out,mult.copy(),why

def tail_concentration(close,w,return_valid=None):
    close=S41.prices(close)
    if type(w) is not int or w not in (63,126):raise ValueError('quality44 tail window')
    valid=np.ones(max(len(close)-1,0),bool) if return_valid is None else np.asarray(return_valid,bool)
    if valid.shape!=(max(len(close)-1,0),):raise ValueError('quality44 return-unit shape')
    loss=np.full(len(valid),np.nan);loss[valid]=np.maximum(0,-np.log(close[1:][valid]/close[:-1][valid]))
    if not np.isfinite(loss[valid]).all():raise ValueError('quality44 invalid log return')
    value=np.full(len(close),np.nan)
    for i in range(w,len(close)):
        window=loss[i-w:i];total=float(window.sum())
        if not np.isfinite(window).all():continue
        value[i]=float(np.partition(window,-3)[-3:].sum()/total) if total>0 else 0.
    return value

def phase_result(mk,pt,t,b,m,cache=None):
    bars=mk.bars[pt.tf][t];validate_bars(bars)
    unit=U.phase_units44(b,bars.day,t)
    if pt.q44_kind=='rank':return np.asarray(b,bool)&unit,np.asarray(m,float).copy(),np.where(b,np.where(unit,'accepted','unit'),'base_off')
    if pt.q44_kind=='giveback':return giveback_phase(b,m,bars.c,pt.q44_x,pt.q44_y,unit)
    if pt.q44_kind!='tail':raise ValueError('unknown44 quality')
    db=mk.bars['D'][t];validate_bars(db)
    dates=np.asarray(db.days,dtype='datetime64[D]')
    if not np.array_equal(dates,np.asarray(db.day,dtype='datetime64[D]')) or np.any(np.diff(dates)<=np.timedelta64(0,'D')):raise ValueError('quality44 own daily order/uniqueness')
    value=tail_concentration(db.c,pt.q44_x,U.return_pairs44(t,dates));known=np.isfinite(value);allowed=known&(value<=pt.q44_y/100)
    reason=np.where(~known,np.where(np.arange(len(value))<pt.q44_x,'history','unit'),np.where(allowed,'accepted','threshold'))
    q,mult,why=S41.episode_filter(b,m,bars.day,dates,allowed,reason)
    return q&unit,mult,np.where(np.asarray(b,bool)&~unit,'unit',why)

def filter_states(mk,pt,base,cache=None):return {t:phase_result(mk,pt,t,b,m,cache)[:2] for t,(b,m) in base.items()}

def diagnostics(mk,pt,cache=None):
    import cel_metr as M
    result={}
    for t,(b,m) in S22.states22(mk,pt,cache).items():
        bars=mk.bars[pt.tf][t];q,_,why=phase_result(mk,pt,t,b,m,cache)
        b=np.asarray(b,bool);starts=b&~np.r_[False,b[:-1]]
        forced=b&~q&np.r_[False,q[:-1]];removed=b&~q
        hypothetical=removed*np.asarray(m,float);issues=U.cash_issues44(bars,hypothetical,t)
        structural=U.structural_days44(bars,hypothetical)
        sr=None if issues else M.bar_series(bars,hypothetical)
        years=bars.day.astype('datetime64[Y]').astype(int)+1970;dyears=bars.days.astype('datetime64[Y]').astype(int)+1970;yy={}
        for year in range(2015,2022):
            entered=starts&(years==year);dm=dyears==year;live=structural[dm]>0
            net=None if issues else (sr['g_close']-sr['cost'])[dm]
            yy[str(year)]={'episodes':int(entered.sum()),'rejected':int((entered&~q).sum()),'phase_exits':int((forced&(years==year)).sum()),'delayed':0,'waiting':0,'timeouts':0,'blocked_days':int(live.sum()),
                          'blocked_positive_pct':float(100*np.mean(net[live]>0)) if not issues and live.any() else None,
                          'known_finance_days':int(live.sum()) if not issues else 0,'unknown_finance_days':int(live.sum()) if issues else 0,
                          'attribution_known':not bool(issues),'attribution_reason':'unit-incomparable hypothetical stream' if issues else '',
                          'reasons':{r:int((entered&(why==r)).sum()) for r in ('history','invalid','threshold','quotes','rate','unit')}}
        result[t]=yy
    return {'episode_diagnostics':result,'attribution':'original phase before allocation; giveback at closed H4; unchanged bar lag',
            'time_proof':'rank/month strictly previous session; tail previous own fullW; giveback frozen original F and CLOSE-only arm/latch, no seat reset',
            'wpa_shadow_control':G.CONTROL,'unit_policy':U.VERSION,'unknown_finance_scope':'entire removed ticker stream if any unpriceable leg; structural counts retained'}
