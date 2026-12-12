"""Previous-own tail/overlap, one joint admission on ORIGINAL C02 phase."""
import numpy as np
import cel_dannye as D
import cel_sel4 as S4
import cel_sel20 as S20
import cel_sel22 as S22
import cel_sel24 as S24
import cel_sel37 as S37
import cel_sel41 as S41
import cel_sel44 as S44
import cel_grid45 as G
import cel_unit44 as U
validate_bars=S44.validate_bars
bar_weight_stats=S41.bar_weight_stats

def shadow_descriptor(pt=None):return G.BASE
def wp_series45(mk,pt,cache=None):return S37.wp_series(mk,shadow_descriptor(pt),cache)

def scores45(mk,pt,f,unit_level=None):
    if pt.q45_kind not in ('tail','breadth','overlap'):raise ValueError('quality45 rank parameters')
    for db in mk.bars['D'].values():validate_bars(db)
    valid=U.level_mask44(mk,pt,f) if unit_level is None else np.asarray(unit_level,bool)
    if valid.shape!=(len(D.TICKERS),):raise ValueError('quality45 LEVEL mask shape')
    high=S24.hh_scores(mk,f,126);momentum=S4.mom_scores(mk,f,63)
    return S20.mean_places(np.where(valid,high,-np.inf),np.where(valid,momentum,-np.inf))

def tail_concentration(close,w,return_valid=None):
    close=S41.prices(close)
    if type(w) is not int or w not in (42,63,84):raise ValueError('quality45 tail window')
    valid=np.ones(max(len(close)-1,0),bool) if return_valid is None else np.asarray(return_valid,bool)
    if valid.shape!=(max(len(close)-1,0),):raise ValueError('quality45 return-pair shape')
    loss=np.full(len(valid),np.nan);loss[valid]=np.maximum(0,-np.log(close[1:][valid]/close[:-1][valid]))
    if not np.isfinite(loss[valid]).all():raise ValueError('quality45 nonfinite log return')
    value=np.full(len(close),np.nan)
    for i in range(w,len(close)):
        window=loss[i-w:i]
        if not np.isfinite(window).all():continue
        total=float(window.sum());value[i]=float(np.partition(window,-3)[-3:].sum()/total) if total>0 else 0.
    return value

def overlap_feature(high,low,w,pair_valid=None):
    high,low=S41.prices(high),S41.prices(low)
    if high.shape!=low.shape or (high<low).any():raise ValueError('quality45 malformed H/L')
    if type(w) is not int or w not in (10,20):raise ValueError('quality45 overlap window')
    valid=np.ones(max(len(high)-1,0),bool) if pair_valid is None else np.asarray(pair_valid,bool)
    if valid.shape!=(max(len(high)-1,0),):raise ValueError('quality45 overlap-pair shape')
    step=np.full(len(valid),np.nan)
    left_h,right_h=high[:-1][valid],high[1:][valid];left_l,right_l=low[:-1][valid],low[1:][valid]
    intersection=np.maximum(0,np.minimum(left_h,right_h)-np.maximum(left_l,right_l));span=np.maximum(left_h,right_h)-np.minimum(left_l,right_l)
    ratio=np.ones(len(span));np.divide(intersection,span,out=ratio,where=span>0)
    if not (np.isfinite(ratio)&(ratio>=0)&(ratio<=1)).all():raise ValueError('quality45 invalid overlap ratio')
    step[valid]=ratio;out=np.full(len(high),np.nan)
    for i in range(w,len(high)):
        values=step[i-w:i]
        if np.isfinite(values).all():out[i]=values.mean()
    return out

def daily_flags45(db,pt,ticker):
    _,high,low,close=validate_bars(db);dates=np.asarray(db.days,dtype='datetime64[D]')
    if not np.array_equal(dates,np.asarray(db.day,dtype='datetime64[D]')) or np.any(np.diff(dates)<=np.timedelta64(0,'D')):raise ValueError('quality45 own daily order/uniqueness')
    pairs=U.return_pairs44(ticker,dates)
    w,q=(pt.q45_x,pt.q45_y) if pt.q45_kind=='tail' else (63,75)
    tail=tail_concentration(close,w,pairs);known=np.isfinite(tail);allowed=known&(tail<=q/100)
    why=np.where(~known,np.where(np.arange(len(close))<w,'history','unit'),np.where(allowed,'accepted','threshold'))
    features={'tail':tail}
    if pt.q45_kind=='overlap':
        overlap=overlap_feature(high,low,pt.q45_x,pairs);ok=np.isfinite(overlap)&(overlap<=pt.q45_y/100)
        reason=np.where(~np.isfinite(overlap),np.where(np.arange(len(close))<pt.q45_x,'history','unit'),np.where(ok,'accepted','threshold'))
        why=np.where(allowed,reason,why);allowed=allowed&ok;features['overlap']=overlap
    elif pt.q45_kind not in ('tail','breadth'):raise ValueError('unknown45 quality')
    return allowed,why,features

def phase_result(mk,pt,t,b,m,cache=None):
    bars=mk.bars[pt.tf][t];validate_bars(bars)
    allowed,reasons,_=daily_flags45(mk.bars['D'][t],pt,t)
    # Both C decisions are already combined on the SAME daily k before ONE
    # episode_filter over unfiltered ORIGINAL b; seat/month/unit cuts cannot reset it.
    q,mult,why=S41.episode_filter(b,m,bars.day,mk.bars['D'][t].days,allowed,reasons)
    unit=U.phase_units44(b,bars.day,t)
    return q&unit,mult,np.where(np.asarray(b,bool)&~unit,'unit',why)

def filter_states(mk,pt,base,cache=None):return {t:phase_result(mk,pt,t,b,m,cache)[:2] for t,(b,m) in base.items()}

def diagnostics(mk,pt,cache=None):
    import cel_metr as M
    result={}
    for t,(b,m) in S22.states22(mk,pt,cache).items():
        bars=mk.bars[pt.tf][t];q,_,why=phase_result(mk,pt,t,b,m,cache)
        b=np.asarray(b,bool);starts=b&~np.r_[False,b[:-1]];forced=b&~q&np.r_[False,q[:-1]]
        hypothetical=(b&~q)*np.asarray(m,float);issues=U.cash_issues44(bars,hypothetical,t);structural=U.structural_days44(bars,hypothetical)
        sr=None if issues else M.bar_series(bars,hypothetical)
        years=bars.day.astype('datetime64[Y]').astype(int)+1970;dyears=bars.days.astype('datetime64[Y]').astype(int)+1970;yy={}
        for year in range(2015,2022):
            entered=starts&(years==year);dm=dyears==year;live=structural[dm]>0;net=None if issues else (sr['g_close']-sr['cost'])[dm]
            yy[str(year)]={'episodes':int(entered.sum()),'rejected':int((entered&~q).sum()),'phase_exits':int((forced&(years==year)).sum()),'delayed':0,'waiting':0,'timeouts':0,'blocked_days':int(live.sum()),
                          'blocked_positive_pct':float(100*np.mean(net[live]>0)) if not issues and live.any() else None,
                          'known_finance_days':int(live.sum()) if not issues else 0,'unknown_finance_days':int(live.sum()) if issues else 0,'attribution_known':not bool(issues),
                          'attribution_reason':'unit-incomparable hypothetical stream' if issues else '',
                          'reasons':{r:int((entered&(why==r)).sum()) for r in ('history','invalid','threshold','quotes','rate','unit')}}
        result[t]=yy
    return {'episode_diagnostics':result,'attribution':'joint feature+unit-quality on ORIGINAL phase before allocation; no separate alpha claim',
            'time_proof':'tail/overlap lookup same previous completed own k at ORIGINAL start, held to ORIGINAL b0; unchanged m/overnight/bar lag',
            'wpa_shadow_control':G.CONTROL,'unit_policy':U.VERSION,'unknown_finance_scope':'entire removed ticker stream if any unpriceable leg; structural counts retained'}
