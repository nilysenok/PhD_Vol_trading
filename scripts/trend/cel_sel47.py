"""Round47 desired book states. One aggregate native position, no M execution."""
import numpy as np
import cel_dannye as D
import cel_grid47 as G
import cel_sel4 as S4
import cel_sel12 as S12
import cel_sel16 as S16
import cel_sel20 as S20
import cel_sel22 as S22
import cel_sel24 as S24
import cel_sel31 as S31
import cel_sel37 as S37
import cel_sel38 as S38
import cel_sel44 as S44
import cel_unit44 as U
validate_bars=S44.validate_bars

class UnitRefusal47(U.UnitPricingError):
    """Only a proven needed UNKNOWN exit/cash leg may continue the declared grid."""
    def __init__(self,code,evidence):
        self.record={'code':code,'needed':True,'evidence':evidence}
        validate_refusal47(self.record)
        super().__init__('book47 needed unit refusal: '+str(self.record))

def validate_refusal47(record,require_context=False):
    import json
    if not isinstance(record,dict) or record.get('needed') is not True:raise ValueError('book47 refusal needed proof')
    e=record.get('evidence');code=record.get('code')
    if not isinstance(e,dict):raise ValueError('book47 refusal evidence')
    if code=='voter_exit_unknown':
        votes=e.get('votes',[])
        if e.get('was_holding') is not True or type(e.get('bar_index')) is not int or e['bar_index']<0 or len(votes)!=3 or any(type(v) is not int or v not in (-1,0,1) for v in votes) or 1 in votes or -1 not in votes:raise ValueError('book47 voter refusal not needed')
    elif code=='unpriceable_actual_carry':
        issues=e.get('issues',[])
        if not isinstance(issues,list) or not issues:raise ValueError('book47 cash refusal needs actual legs')
        for issue in issues:
            if issue.get('leg') not in ('close','next_gap','next_intrabar') or not np.isfinite(issue.get('exposure',np.nan)) or issue['exposure']==0:raise ValueError('book47 cash refusal empty/nonfinite leg')
    else:raise ValueError('book47 unrecognized unit refusal')
    if require_context and (e.get('ticker') not in D.TICKERS or (code=='voter_exit_unknown' and ('decision_day' not in e or type(e.get('decision_key')) is not int))):raise ValueError('book47 refusal context absent')
    json.dumps(record,allow_nan=False)
    return record

def shadow_descriptor(pt=None):return G.BASE
def wp_series47(mk,pt=None,cache=None):return S37.wp_series(mk,G.BASE,cache)
def scores47(mk,pt,f,unit_level=None):
    valid=U.level_mask44(mk,pt,f) if unit_level is None else _bool(unit_level,(len(D.TICKERS),))
    return S20.mean_places(np.where(valid,S24.hh_scores(mk,f,126),-np.inf),np.where(valid,S4.mom_scores(mk,f,63),-np.inf))

def _bool(x,shape):
    a=np.asarray(x)
    if a.dtype.kind!='b' or a.shape!=shape:raise ValueError('book47 bool shape/type')
    return a

def _prices(x):
    a=np.asarray(x,float)
    if a.ndim!=1 or not (np.isfinite(a)&(a>0)).all():raise ValueError('book47 invalid price')
    return a

def _days(x,strict=True):
    a=np.asarray(x,dtype='datetime64[D]')
    if a.ndim!=1 or np.isnat(a).any() or np.any(np.diff(a)<np.timedelta64(1 if strict else 0,'D')):raise ValueError('book47 own calendar')
    return a

def calendar_events(days,k=1,e=1):
    """Observed global session events; datetime64[M] parity from1970, online count."""
    days=_days(days)
    if type(k) is not int or type(e) is not int or k<1 or e not in (1,2):raise ValueError('book47 calendar parameters')
    month=days.astype('datetime64[M]').astype(int);out=np.zeros(len(days),bool);last=None;n=0
    for i,m in enumerate(month):
        n=n+1 if m==last else 1;last=m
        out[i]=n==k and m%e==0
    return out

def daily_donchian(high,low,close,n,comparison_valid=None):
    """Canonical completed-D state: -1 UNKNOWN, 0 cash, 1 long; strict breaks."""
    high,low,close=_prices(high),_prices(low),_prices(close)
    if high.shape!=close.shape or low.shape!=close.shape or np.any(low>close) or np.any(close>high):raise ValueError('book47 malformed daily OHLC')
    if type(n) is not int or n<1:raise ValueError('book47 Donchian width')
    valid=np.ones(len(close),bool) if comparison_valid is None else _bool(comparison_valid,close.shape)
    state=np.zeros(len(close),np.int8);why=np.full(len(close),'history',object);on=0
    for k in range(n,len(close)):
        if not valid[k]:on=-1;why[k]='unit'
        elif close[k]>max(high[k-n:k]):on=1;why[k]='upper'
        elif close[k]<min(low[k-n:k]):on=0;why[k]='lower'
        else:why[k]='unknown_inside' if on<0 else 'inside'
        state[k]=on
    return state,why

def vote_phase(votes,q):
    """Three-valued quorum entry, hold until known zero; unresolved exit STOP."""
    v=np.asarray(votes)
    if v.ndim!=2 or v.shape[1]!=3 or not np.isin(v,[-1,0,1]).all() or type(q) is not int or q not in (2,3):raise ValueError('book47 votes shape/value/quorum')
    out=np.zeros(len(v),bool);why=np.full(len(v),'flat',object);on=False
    for i,row in enumerate(v):
        long=int((row==1).sum());unknown=int((row==-1).sum())
        if on:
            if long:why[i]='hold'
            elif unknown:raise UnitRefusal47('voter_exit_unknown',{'bar_index':i,'votes':[int(x) for x in row],'was_holding':True})
            else:on=False;why[i]='exit'
        elif long>=q:on=True;why[i]='entry'
        elif long+unknown>=q:why[i]='unknown_entry'
        else:why[i]='below_quorum'
        out[i]=on
    return out,why

def pullback_setup(close,n,pair_valid=None):
    close=_prices(close)
    if type(n) is not int or n not in (2,3):raise ValueError('book47 pullback width')
    valid=np.ones(max(len(close)-1,0),bool) if pair_valid is None else _bool(pair_valid,(max(len(close)-1,0),))
    out=np.zeros(len(close),bool);why=np.full(len(close),'history',object)
    for k in range(n+1,len(close)):
        if not valid[k-n-1:k].all():why[k]='unit';continue
        c=close[k-n-1:k+1];out[k]=bool(np.all(c[:-2]>c[1:-1]) and c[-1]>c[-2]);why[k]='setup' if out[k] else 'pattern'
    return out,why

def pullback_phase(days,keys,st,eligible,setup_keys,setup_ok,t):
    """Setup keys available only on first own H4 event; session timer precedes lag."""
    days=_days(days,False);keys=np.asarray(keys)
    n=len(days);st=_bool(st,(n,));eligible=_bool(eligible,(n,));setup_ok=_bool(setup_ok,(n,));setup_keys=np.asarray(setup_keys)
    if keys.shape!=(n,) or setup_keys.shape!=(n,) or keys.dtype.kind not in 'iu' or setup_keys.dtype.kind not in 'iu' or np.any(np.diff(keys)<=0) or type(t) is not int or t not in (1,3):raise ValueError('book47 pullback clock/timer')
    if np.any((setup_keys>=0)&(setup_keys>=keys)):raise ValueError('book47 setup key not completed before decision')
    out=np.zeros(n,bool);why=np.full(n,'off',object);on=False;last_setup=-1;last_exit=-1;session=-1;day=None;anchor=0
    for i,d in enumerate(days):
        if d!=day:session+=1;day=d
        event=setup_keys[i]>=0 and setup_keys[i]!=last_setup
        if event:last_setup=int(setup_keys[i])
        if on:
            if not st[i] or not eligible[i] or session-anchor>=t:
                on=False;last_exit=int(keys[i]);why[i]='exit_st' if not st[i] else 'exit_seat' if not eligible[i] else 'timeout'
            elif event:why[i]='discard_held'
            else:why[i]='hold'
        elif event:
            if setup_keys[i]<=last_exit:why[i]='stale'
            elif setup_ok[i] and st[i] and eligible[i]:on=True;anchor=session;why[i]='entry'
            else:why[i]='discard_first'
        out[i]=on
    return out,why

def _review(mk,pt,f,wp,flags):
    quality=U.review_quality44(mk,pt,f,wp);score=scores47(mk,pt,f,quality['level'])
    order=S16.ranking(score);row=np.full(len(D.TICKERS),-1,np.int64);row[:len(order)]=order
    ok=S4.abs_pass(mk,f,flags)&S38.wp_ok(S38.wp_values(wp,f,G.BASE),G.BASE)&quality['ok']
    return row,ok

def review47(mk,pt,cache=None,k=1,e=1):
    cal=_days(mk.cal['D']);events=cal[calendar_events(cal,k,e)];wp=wp_series47(mk,pt,cache);flags=S4.abs_flags(mk,63)
    rows=[_review(mk,pt,f,wp,flags) for f in events];shape=(len(events),len(D.TICKERS))
    return events,np.asarray([x[0] for x in rows],np.int64).reshape(shape),np.asarray([x[1] for x in rows],bool).reshape(shape)

def _ranks(grid,review):
    dates,order,ok=review;days=(grid//64).astype('datetime64[D]');mi=np.searchsorted(dates,days,side='right')
    return np.vstack([np.full((1,len(D.TICKERS)),-1,np.int64),order]),mi,np.vstack([np.zeros((1,len(D.TICKERS)),bool),ok])

def _allocated(sig,mul,grid,review):
    order,mi,ok=_ranks(grid,review);held=S12._alloc(sig&ok[mi],mi.astype(np.int64),order,3,3,False)
    native=S12.hold_weight(held.sum(axis=1),'S50',3)[:,None]*held*mul
    return held,native,ok[mi],order[mi]

def _on_grid(tk,keys,grid,states):
    sig=np.zeros((len(grid),len(D.TICKERS)),bool);mul=np.ones(sig.shape)
    for t in tk:
        j=D.TICKERS.index(t);sig[:,j]=S12.on_grid(grid,keys[t],states[t][0],False);mul[:,j]=S12.on_grid(grid,keys[t],states[t][1],1.)
    return sig,mul

def _daily_state(mk,t,n):
    db=mk.bars['D'][t];_,h,l,c=validate_bars(db);days=_days(db.days)
    if not np.array_equal(days,np.asarray(db.day,dtype='datetime64[D]')):raise ValueError('book47 daily endpoint clock')
    valid=np.ones(len(days),bool)
    for k in range(n,len(days)):valid[k]=bool(U.pair_ok(t,days[k-n:k],days[k],days[k]+np.timedelta64(1,'D')).all())
    return days,*daily_donchian(h,l,c,n,valid)

def _mult(mk,t,raw):return S12.entry_mult(np.asarray(raw,float),S12.flag_of(mk,G.BASE,100,t),.5)
def _unit(mk,t,raw):return np.asarray(raw,bool)&U.phase_units44(raw,mk.bars['H4'][t].day,t)

def _satellite(mk,t,st,eligible,pt):
    b=mk.bars['H4'][t];db=mk.bars['D'][t];_,_,_,close=validate_bars(db);days=_days(db.days);keys=S12.bar_keys(b)
    if not np.array_equal(days,np.asarray(db.day,dtype='datetime64[D]')):raise ValueError('book47 daily clock')
    valid=U.return_pairs44(t,days);setup,reasons=pullback_setup(close,pt.q47_x,valid)
    previous=np.searchsorted(days,b.day,side='left')-1;pastkey=np.full(len(b.c),-1,np.int64);accepted=np.zeros(len(b.c),bool);setup_st=np.zeros(len(b.c),bool)
    for i,k in enumerate(previous):
        if k<0:continue
        # Last H4 of an already completed own D; current D never supplies a value.
        last=int(np.searchsorted(b.day,days[k],side='right'))-1
        if last<0 or b.day[last]!=days[k]:continue
        pastkey[i]=keys[last];setup_st[i]=bool(st[last]);accepted[i]=bool(setup[k] and setup_st[i])
    raw,why=pullback_phase(b.day,keys,st,eligible,pastkey,accepted,pt.q47_y)
    return raw,_mult(mk,t,raw),why,{'setup':setup,'setup_reason':reasons,'previous_daily':previous,'setup_key':pastkey,'setup_st':setup_st,'current_st':np.asarray(st,bool),'first_event':(pastkey>=0)&np.r_[True,pastkey[1:]!=pastkey[:-1]],'setup_accepted':accepted}

def _guard(mk,tk,keys,grid,native):
    if not np.isfinite(native).all() or (native<0).any() or (native/17>.5+1e-9).any() or (native.sum(axis=1)/17>1+1e-9).any():raise ValueError('book47 desired capital/stock bound')
    effective={k:np.zeros_like(native) for k in ('s','p','pp')}
    for t in tk:
        j=D.TICKERS.index(t);b=mk.bars['H4'][t];s=native[np.searchsorted(grid,keys[t]),j];validate_bars(b);issues=U.cash_issues44(b,s,t)
        if issues:raise UnitRefusal47('unpriceable_actual_carry',{'ticker':t,'issues':issues})
        for label,a in zip(effective,U.effective44(b,s)):effective[label][:,j]=S12.on_grid(grid,keys[t],a,0.)
    for label,a in effective.items():
        if not np.isfinite(a).all() or (abs(a)/17>.5+1e-9).any() or (abs(a).sum(axis=1)/17>1+1e-9).any():raise ValueError('book47 actual '+label+' capital/stock bound')
    return effective

def book_grid47(mk,pt,cache=None):
    if pt.q47_kind not in ('calendar','votes','pullback') or pt.o('top')!=3:raise ValueError('book47 descriptor')
    token=('book47',id(mk),pt.name)
    if cache is not None and token in cache:
        old,result=cache[token]
        if old is not mk:raise ValueError('book47 market identity')
        return result
    states=S22.states22(mk,G.BASE,cache);tk=[t for t in D.TICKERS if t in states]
    if not tk:raise ValueError('book47 no own bars')
    for t in tk:validate_bars(mk.bars['H4'][t]);validate_bars(mk.bars['D'][t])
    keys={t:S12.bar_keys(mk.bars['H4'][t]) for t in tk};grid=np.unique(np.concatenate(list(keys.values())))
    core={t:(_unit(mk,t,states[t][0]),np.asarray(states[t][1],float)) for t in tk}
    sig,mul=_on_grid(tk,keys,grid,core);monthly=review47(mk,pt,cache);h1,p1,gate,order=_allocated(sig,mul,grid,monthly)
    reviews=[monthly];books=[p1];held=[h1];raws={'core':states};events={};reasons={}
    if pt.q47_kind=='calendar':
        alternate=review47(mk,pt,cache,pt.q47_x,pt.q47_y);h2,p2,_,_=_allocated(sig,mul,grid,alternate)
        books=[p1,p2];held=[h1,h2];reviews.append(alternate)
    elif pt.q47_kind=='votes':
        rawvotes=S31.raw_states(mk,G.BASE,cache);new={};original={}
        for t in tk:
            b=mk.bars['H4'][t];dd,ds,dwhy=_daily_state(mk,t,pt.q47_x);ix=np.searchsorted(dd,b.day,side='left')-1
            w=np.where(ix>=0,ds[np.maximum(ix,0)],0);votes=np.column_stack([np.asarray(x,np.int8) for x in rawvotes[t]]+[w])
            try:raw,why=vote_phase(votes,pt.q47_y)
            except UnitRefusal47 as error:
                i=error.record['evidence']['bar_index'];error.record['evidence'].update(ticker=t,decision_key=int(keys[t][i]),decision_day=str(b.day[i]));raise
            m=_mult(mk,t,raw);new[t]=(_unit(mk,t,raw),m);original[t]=(raw,m)
            events[t]={'votes':votes,'daily_state':ds,'daily_reason':dwhy,'previous_daily':ix};reasons[t]=why
        vs,vm=_on_grid(tk,keys,grid,new);h,p,_,_=_allocated(vs,vm,grid,monthly);books=[p];held=[h];raws={'votes':original}
    else:
        rawvotes=S31.raw_states(mk,G.BASE,cache);new={};original={}
        for t in tk:
            j=D.TICKERS.index(t);ix=np.searchsorted(grid,keys[t]);inpool=(order[ix,:3]==j).any(axis=1)&gate[ix,j]
            raw,m,why,detail=_satellite(mk,t,np.asarray(rawvotes[t][0],bool),inpool,pt)
            new[t]=(_unit(mk,t,raw),m);original[t]=(raw,m);events[t]=detail;reasons[t]=why
        ss,sm=_on_grid(tk,keys,grid,new);h2,p2,_,_=_allocated(ss,sm,grid,monthly);books=[p1,p2];held=[h1,h2];reviews.append(monthly);raws['satellite']=original
    native=books[0] if len(books)==1 else .5*books[0]+.5*books[1]
    effective=_guard(mk,tk,keys,grid,native)
    result={'tickers':tk,'keys':keys,'grid':grid,'held':held,'books':books,'native':native,'effective':effective,'reviews':reviews,'raw':raws,'original_core':states,'events':events,'reasons':reasons,'book_weights':[1.] if len(books)==1 else [.5,.5]}
    if cache is not None:cache[token]=(mk,result)
    return result

def positions47(mk,pt,cache=None):
    r=book_grid47(mk,pt,cache)
    return {t:r['native'][np.searchsorted(r['grid'],r['keys'][t]),D.TICKERS.index(t)] for t in r['tickers']}
