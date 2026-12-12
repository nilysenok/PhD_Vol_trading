"""Card46 realised past shapes; exact-decision pair checks and ORIGINAL latch."""
import numpy as np
import cel_dannye as D
import cel_sel4 as S4
import cel_sel20 as S20
import cel_sel22 as S22
import cel_sel24 as S24
import cel_sel37 as S37
import cel_sel41 as S41
import cel_sel44 as S44
import cel_grid46 as G
import cel_unit44 as U
validate_bars=S44.validate_bars
bar_weight_stats=S41.bar_weight_stats

def shadow_descriptor(pt=None):return G.BASE
def wp_series46(mk,pt,cache=None):return S37.wp_series(mk,shadow_descriptor(pt),cache)
def scores46(mk,pt,f,unit_level=None):
    if pt.q46_kind not in ('autocorr','downside','disagreement'):raise ValueError('quality46 kind')
    for db in mk.bars['D'].values():validate_bars(db)
    valid=U.level_mask44(mk,pt,f) if unit_level is None else np.asarray(unit_level,bool)
    if valid.shape!=(len(D.TICKERS),):raise ValueError('quality46 LEVEL shape')
    high=S24.hh_scores(mk,f,126);momentum=S4.mom_scores(mk,f,63)
    return S20.mean_places(np.where(valid,high,-np.inf),np.where(valid,momentum,-np.inf))

def _mask(valid,n):
    out=np.ones(n,bool) if valid is None else np.asarray(valid,bool)
    if out.shape!=(n,):raise ValueError('quality46 pair-mask shape')
    return out

def _window(w,minimum=1):
    if type(w) is not int or w<minimum:raise ValueError('quality46 invalid window')

def _logs(right,left):
    try:
        with np.errstate(over='raise',divide='raise',invalid='raise'):
            out=np.log(right/left)
    except FloatingPointError as error:raise ValueError('quality46 invalid known log ratio') from error
    if not np.isfinite(out).all():raise ValueError('quality46 nonfinite known log')
    return out

def _returns(close,valid):
    r=np.full(max(len(close)-1,0),np.nan);r[valid]=_logs(close[1:][valid],close[:-1][valid]);return r

def lag1_corr(close,w,return_valid=None):
    close=S41.prices(close);_window(w,2);valid=_mask(return_valid,max(len(close)-1,0))
    out=np.full(len(close),np.nan);r=_returns(close,valid)
    for k in range(w,len(close)):
        if not valid[k-w:k].all():continue
        rr=r[k-w:k];x=rr[:-1];y=rr[1:]
        try:
            with np.errstate(over='raise',divide='raise',invalid='raise'):
                x=x-x.mean();y=y-y.mean();sx=float(np.sum(x*x));sy=float(np.sum(y*y))
                if sx==0 or sy==0:continue
                value=float(np.sum(x*y)/np.sqrt(sx*sy))
        except FloatingPointError as error:raise ValueError('quality46 autocorrelation intermediate') from error
        if not np.isfinite(value):raise ValueError('quality46 nonfinite correlation')
        out[k]=value
    return out

def downside_square(close,w,return_valid=None):
    close=S41.prices(close);_window(w);valid=_mask(return_valid,max(len(close)-1,0))
    out=np.full(len(close),np.nan);r=_returns(close,valid)
    for k in range(w,len(close)):
        if not valid[k-w:k].all():continue
        rr=r[k-w:k]
        if (rr==0).all():out[k]=.5;continue
        try:
            with np.errstate(over='raise',divide='raise',invalid='raise'):
                denominator=float(np.sum(rr*rr));negative=np.minimum(rr,0)
                if denominator==0:raise ValueError('quality46 nonzero-return square underflow')
                value=float(np.sum(negative*negative)/denominator)
        except FloatingPointError as error:raise ValueError('quality46 downside intermediate') from error
        if not np.isfinite(value):raise ValueError('quality46 nonfinite downside share')
        out[k]=value
    return out

def gap_body_disagreement(open,close,w,gap_valid=None,intra_valid=None):
    open,close=S41.prices(open),S41.prices(close);_window(w)
    if open.shape!=close.shape:raise ValueError('quality46 O/C shape')
    valid=_mask(gap_valid,max(len(close)-1,0))&_mask(intra_valid,max(len(close)-1,0))
    gap=np.full(len(valid),np.nan);body=gap.copy()
    gap[valid]=_logs(open[1:][valid],close[:-1][valid]);body[valid]=_logs(close[1:][valid],open[1:][valid])
    out=np.full(len(close),np.nan)
    for k in range(w,len(close)):
        if not valid[k-w:k].all():continue
        g,h=gap[k-w:k],body[k-w:k]
        out[k]=float(np.sum(((g>0)&(h<0))|((g<0)&(h>0)))/w)
    return out

def _daily(db):
    arrays=validate_bars(db);days=np.asarray(db.days,dtype='datetime64[D]')
    if not np.array_equal(days,np.asarray(db.day,dtype='datetime64[D]')) or np.isnat(days).any() or np.any(np.diff(days)<=np.timedelta64(0,'D')):raise ValueError('quality46 own calendar/order/uniqueness')
    return arrays,days

def _one(arrays,days,k,d,pt,ticker):
    w,q=pt.q46_x,pt.q46_y;kind=pt.q46_kind
    if kind not in ('autocorr','downside','disagreement'):raise ValueError('quality46 kind')
    if k<w:return False,'history',np.nan
    if np.isnat(d) or days[k]>=d:raise ValueError('quality46 incomplete own endpoint')
    left,right=days[k-w:k],days[k-w+1:k+1]
    valid=U.pair_ok(ticker,left,right,d,include_current=False)
    intra=U.pair_ok(ticker,right,right,d,include_current=False) if kind=='disagreement' else None
    if not valid.all() or (intra is not None and not intra.all()):return False,'unit',np.nan
    o,_,_,c=arrays;cc=c[k-w:k+1]
    if kind=='autocorr':value=lag1_corr(cc,w,valid)[-1]
    elif kind=='downside':value=downside_square(cc,w,valid)[-1]
    else:value=gap_body_disagreement(o[k-w:k+1],cc,w,valid,intra)[-1]
    if not np.isfinite(value):
        if kind!='autocorr':raise ValueError('quality46 unexpected unknown valid feature')
        return False,'constant',value
    admitted=value>=q/100 if kind=='autocorr' else value<=q/100
    return bool(admitted),'accepted' if admitted else 'threshold',value

def daily_flags46(db,pt,ticker,decision_day=None):
    arrays,days=_daily(db);allowed=np.zeros(len(days),bool);why=np.full(len(days),'history',dtype=object);value=np.full(len(days),np.nan)
    for k in range(len(days)):
        d=days[k]+np.timedelta64(1,'D') if decision_day is None else np.datetime64(decision_day,'D')
        if np.isnat(d):raise ValueError('quality46 missing decision date')
        if days[k]>=d:continue
        allowed[k],why[k],value[k]=_one(arrays,days,k,d,pt,ticker)
    return allowed,why,{pt.q46_kind:value}

def phase_result(mk,pt,t,b,m,cache=None):
    bars=mk.bars[pt.tf][t];validate_bars(bars);arrays,days=_daily(mk.bars['D'][t])
    b=np.asarray(b,bool);mult=np.array(m,float,copy=True)
    if b.ndim!=1 or b.shape!=mult.shape or b.shape!=np.asarray(bars.day).shape or not np.isfinite(mult).all():raise ValueError('quality46 ORIGINAL state/multiplier shape')
    q=np.zeros(len(b),bool);why=np.full(len(b),'off',dtype=object);admitted=False;reason='off'
    for i,on in enumerate(b):
        if not on:admitted=False;reason='off';continue
        if i==0 or not b[i-1]:
            d=np.datetime64(bars.day[i],'D');k=int(np.searchsorted(days,d,side='left'))-1
            admitted,reason,_=_one(arrays,days,k,d,pt,t)
        q[i]=admitted;why[i]=reason
    unit=U.phase_units44(b,bars.day,t)
    return q&unit,mult,np.where(b&~unit,'unit',why)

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
                          'reasons':{r:int((entered&(why==r)).sum()) for r in ('history','unit','constant','threshold','accepted')}}
        result[t]=yy
    return {'episode_diagnostics':result,'attribution':'joint feature+unit-quality on ORIGINAL phase before allocation; no separate alpha claim',
            'time_proof':'card46 feature at exact previous completed own k at ORIGINAL start, held to ORIGINAL b0; unchanged m/overnight/bar lag',
            'wpa_shadow_control':G.CONTROL,'unit_policy':U.VERSION,'unknown_finance_scope':'entire removed ticker stream if any unpriceable leg; structural counts retained'}
