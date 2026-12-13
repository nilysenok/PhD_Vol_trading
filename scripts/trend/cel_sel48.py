# coding: utf-8
"""Hybrid48 desired native books; no monetary engine or market-file reads."""
import numpy as np
import cel_dannye as D
import cel_grid48 as G
import cel_grid46 as G46
import cel_sel12 as S12
import cel_sel22 as S22
import cel_sel46 as S46
import cel_sel47 as S47
import cel_unit44 as U
validate_bars=S47.validate_bars
_bool,_prices,_days=S47._bool,S47._prices,S47._days

def shadow_descriptor(pt=None):return G.BASE
def wp_series48(mk,pt=None,cache=None):return S47.wp_series47(mk,pt,cache)
def scores48(mk,pt,f,unit_level=None):return S47.scores47(mk,pt,f,unit_level)
def review48(mk,pt,cache=None):return S47.review47(mk,pt,cache)

class UnitRefusal48(U.UnitPricingError):
    def __init__(self,code,evidence):
        self.record={'code':code,'needed':True,'evidence':evidence}
        validate_refusal48(self.record)
        super().__init__('book48 needed unit refusal: '+str(self.record))

def validate_refusal48(record,require_context=False):
    import json
    if not isinstance(record,dict) or record.get('needed') is not True:raise ValueError('book48 needed proof')
    e=record.get('evidence');code=record.get('code')
    if not isinstance(e,dict):raise ValueError('book48 evidence')
    if code in ('ma_exit_unknown','rsi_exit_unknown'):
        if e.get('was_holding') is not True or e.get('comparison_unknown') is not True or type(e.get('bar_index')) is not int or e['bar_index']<0:raise ValueError('book48 exit not needed')
        if code=='rsi_exit_unknown' and (e.get('first_event') is not True or e.get('seat_ok') is not True or type(e.get('timer_age')) is not int or not 0<=e['timer_age']<5):raise ValueError('book48 RSI exit priority')
        if require_context:
            c=e.get('comparison',{});valid=c.get('valid',[]);left=c.get('used_left_days',[]);right=c.get('used_right_days',[])
            if not isinstance(left,list) or not isinstance(right,list) or not isinstance(valid,list) or not valid or any(type(v) is not bool for v in valid) or all(valid) or len(valid)!=len(left) or len(valid)!=len(right) or type(c.get('include_current')) is not bool or c.get('decision_day')!=e.get('decision_day'):raise ValueError('book48 actual used unit comparison required')
            if c['include_current']!=(code=='ma_exit_unknown') or any(not isinstance(d,str) or np.isnat(np.datetime64(d,'D')) for d in left+right):raise ValueError('book48 comparison clock')
            ld,rd=np.asarray(left,dtype='datetime64[D]'),np.asarray(right,dtype='datetime64[D]');dd=np.datetime64(e['decision_day'],'D')
            if ((ld>dd)|(rd>dd)).any() or (code=='rsi_exit_unknown' and ((ld==dd)|(rd==dd)).any()):raise ValueError('book48 comparison incomplete')
    elif code=='unpriceable_actual_carry':
        issues=e.get('issues',[])
        if not isinstance(issues,list) or not issues:raise ValueError('book48 actual legs absent')
        for issue in issues:
            if issue.get('leg') not in ('close','next_gap','next_intrabar') or type(issue.get('exposure')) not in (int,float,np.float64) or not np.isfinite(issue['exposure']) or issue['exposure']==0:raise ValueError('book48 invalid actual leg')
    else:raise ValueError('book48 unrecognized unit refusal')
    if require_context:
        if e.get('ticker') not in D.TICKERS or type(e.get('decision_key')) is not int or not isinstance(e.get('decision_day'),str) or np.isnat(np.datetime64(e['decision_day'],'D')):raise ValueError('book48 refusal decision context')
        if e['decision_key']//64!=int(np.datetime64(e['decision_day'],'D').astype(np.int64)):raise ValueError('book48 refusal key/day mismatch')
    json.dumps(record,allow_nan=False);return record

def affine_native48(n1,n2,alpha):
    a,b=np.asarray(n1,np.float64),np.asarray(n2,np.float64)
    if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or (a<0).any() or (b<0).any() or type(alpha) not in (int,float,np.float64) or not np.isfinite(alpha) or not 0<=alpha<=1:raise ValueError('book48 affine inputs')
    if alpha==0:return a.copy()
    if alpha==1:return b.copy()
    try:
        with np.errstate(over='raise',invalid='raise'):
            delta=np.subtract(b,a);weighted=np.multiply(np.float64(alpha),delta);out=np.add(a,weighted)
    except FloatingPointError as error:raise ValueError('book48 affine overflow') from error
    if not np.isfinite(out).all():raise ValueError('book48 affine nonfinite')
    return out

def ma_phase(close,l,ratio,comparison_valid=None):
    close=_prices(close)
    if type(l) is not int or type(ratio) is not int or l<1 or ratio<1:raise ValueError('book48 MA parameters')
    n=len(close);width=l*ratio;valid=np.ones(n,bool) if comparison_valid is None else _bool(comparison_valid,(n,))
    raw=np.zeros(n,bool);why=np.full(n,'history',object);state=0
    for i in range(width-1,n):
        try:
            with np.errstate(over='raise',invalid='raise'):fast=float(np.mean(close[i-l+1:i+1]));slow=float(np.mean(close[i-width+1:i+1]))
        except FloatingPointError as error:raise ValueError('book48 nonfinite computed MA') from error
        if not np.isfinite(fast) or not np.isfinite(slow):raise ValueError('book48 nonfinite computed MA')
        if np.all(close[i-l+1:i+1]==close[i-l+1]):fast=float(close[i-l+1])
        if np.all(close[i-width+1:i+1]==close[i-width+1]):slow=float(close[i-width+1])
        if not valid[i]:
            if state==1:raise UnitRefusal48('ma_exit_unknown',{'was_holding':True,'bar_index':i,'comparison_unknown':True})
            state=-1;why[i]='unit'
        elif fast>slow:state=1;why[i]='long'
        elif fast<slow:state=0;why[i]='flat'
        else:why[i]='equal_unknown' if state<0 else 'equal'
        raw[i]=state==1
    return raw,why

def rsi_values(close,n,pair_valid=None):
    close=_prices(close)
    if type(n) is not int or n not in (2,3):raise ValueError('book48 RSI width')
    valid=np.ones(max(len(close)-1,0),bool) if pair_valid is None else _bool(pair_valid,(max(len(close)-1,0),))
    value=np.full(len(close),np.nan);why=np.full(len(close),'history',object)
    for k in range(n,len(close)):
        if not valid[k-n:k].all():why[k]='unit';continue
        rr=S46._logs(close[k-n+1:k+1],close[k-n:k])
        try:
            with np.errstate(over='raise',divide='raise',invalid='raise'):
                gain=float(np.sum(np.maximum(rr,0)));loss=float(np.sum(np.maximum(-rr,0)));den=gain+loss
                v=50. if gain==0 and loss==0 else float(100*(gain/den))
        except FloatingPointError as error:raise ValueError('book48 RSI arithmetic') from error
        if not np.isfinite(v):raise ValueError('book48 nonfinite known RSI')
        value[k]=v;why[k]='known'
    return value,why

def rsi_phase(days,keys,rsi,rsi_previous,eligible,entry_gate,q,unknown_unit=None):
    gate=_bool(entry_gate,(len(days),))
    return _rsi_engine(days,keys,rsi,rsi_previous,eligible,lambda i:bool(gate[i]),q,unknown_unit)

def _rsi_engine(days,keys,rsi,rsi_previous,eligible,gate_at,q,unknown_unit=None):
    days=_days(days,False);keys=np.asarray(keys);n=len(days)
    if keys.shape!=(n,) or keys.dtype.kind not in 'iu' or np.any(np.diff(keys)<=0) or type(q) is not int or q not in (10,20):raise ValueError('book48 RSI clock/threshold')
    if not np.array_equal(keys//64,days.astype(np.int64)):raise ValueError('book48 RSI key/day mismatch')
    now,prev=np.asarray(rsi,float),np.asarray(rsi_previous,float)
    if now.shape!=(n,) or prev.shape!=(n,) or np.isinf(now).any() or np.isinf(prev).any():raise ValueError('book48 RSI value shape/Inf')
    for a in (now,prev):
        if ((a[np.isfinite(a)]<0)|(a[np.isfinite(a)]>100)).any():raise ValueError('book48 RSI range')
    eligible=_bool(eligible,(n,));unit=np.zeros(n,bool) if unknown_unit is None else _bool(unknown_unit,(n,))
    raw=np.zeros(n,bool);why=np.full(n,'off',object);on=False;session=-1;last_day=None;anchor=0
    for i,d in enumerate(days):
        first=d!=last_day
        if first:session+=1;last_day=d
        if on:
            age=session-anchor
            if not eligible[i] or age>=5:on=False;why[i]='seat_exit' if not eligible[i] else 'timer_exit'
            elif first:
                if np.isnan(now[i]):
                    if not unit[i]:raise ValueError('book48 held RSI UNKNOWN not proven unit')
                    raise UnitRefusal48('rsi_exit_unknown',{'was_holding':True,'bar_index':i,'comparison_unknown':True,'first_event':True,'seat_ok':True,'timer_age':age})
                if now[i]>=50:on=False;why[i]='rsi_exit'
                else:why[i]='hold'
            else:why[i]='hold'
        elif first:
            if np.isfinite(now[i]) and np.isfinite(prev[i]) and now[i]<q<=prev[i]:
                if eligible[i] and gate_at(i):on=True;anchor=session;why[i]='entry'
                else:why[i]='discard_first'
            else:why[i]='unknown_entry' if np.isnan(now[i]) or np.isnan(prev[i]) else 'no_cross'
        raw[i]=on
    return raw,why

def _comparison(t,left,right,decision,include_current):
    left,right=np.broadcast_arrays(np.asarray(left,dtype='datetime64[D]'),np.asarray(right,dtype='datetime64[D]'))
    valid=U.pair_ok(t,left,right,decision,include_current=include_current)
    return {'used_left_days':[str(x) for x in left.flat],'used_right_days':[str(x) for x in right.flat],'decision_day':str(np.datetime64(decision,'D')),'include_current':include_current,'valid':[bool(x) for x in valid.flat]}

def _context(error,t,b,keys,comparison):
    i=error.record['evidence']['bar_index'];error.record['evidence'].update(ticker=t,decision_key=int(keys[i]),decision_day=str(b.day[i]),comparison=comparison[i]);validate_refusal48(error.record,True)

def _ma_book(mk,t,pt,keys):
    b=mk.bars['H4'][t];_,_,_,close=validate_bars(b);width=pt.q48_x*pt.q48_y;valid=np.ones(len(close),bool);comparisons=[{} for _ in close]
    for i in range(width-1,len(close)):
        comparisons[i]=_comparison(t,b.day[i-width+1:i+1],b.day[i],b.day[i],True);valid[i]=all(comparisons[i]['valid'])
    try:raw,why=ma_phase(close,pt.q48_x,pt.q48_y,valid)
    except UnitRefusal48 as error:_context(error,t,b,keys,comparisons);raise
    return raw,why,{'ma_valid':valid,'comparison_rows':comparisons,'raw_reason':why}

def _rsi_at(close,days,k,d,t,n):
    if k<n:return np.nan,'history',{}
    c=_comparison(t,days[k-n:k],days[k-n+1:k+1],d,False)
    v,why=rsi_values(close[k-n:k+1],n,np.asarray(c['valid'],bool))
    return v[-1],why[-1],c

def _rsi_book(mk,t,pt,keys,eligible):
    b=mk.bars['H4'][t];db=mk.bars['D'][t];_,_,_,close=validate_bars(db);days=_days(db.days)
    if not np.array_equal(days,np.asarray(db.day,dtype='datetime64[D]')):raise ValueError('book48 daily endpoint clock')
    previous=np.searchsorted(days,b.day,side='left')-1;n=len(b.c);now=np.full(n,np.nan);prev=now.copy();why=np.full(n,'history',object);gate=np.zeros(n,bool);unit=gate.copy();comparisons=[{} for _ in range(n)]
    first=np.r_[True,b.day[1:]!=b.day[:-1]]
    for i in np.flatnonzero(first):
        k=int(previous[i]);d=b.day[i]
        if k<0:continue
        now[i],why[i],comparisons[i]=_rsi_at(close,days,k,d,t,pt.q48_x);prev[i],_,_=_rsi_at(close,days,k-1,d,t,pt.q48_x);unit[i]=why[i]=='unit'
    def gate_at(i):
        k=int(previous[i]);d=b.day[i]
        if k<199:return False
        valid=U.pair_ok(t,days[k-199:k+1],days[k],d)
        if not valid.all():return False
        try:
            with np.errstate(over='raise',invalid='raise'):mean=float(np.mean(close[k-199:k+1]))
        except FloatingPointError as error:raise ValueError('book48 SMA200 arithmetic') from error
        if not np.isfinite(mean):raise ValueError('book48 nonfinite SMA200')
        if np.all(close[k-199:k+1]==close[k-199]):mean=float(close[k-199])
        gate[i]=close[k]>mean
        return bool(gate[i])
    try:raw,reason=_rsi_engine(b.day,keys,now,prev,eligible,gate_at,pt.q48_y,unit)
    except UnitRefusal48 as error:_context(error,t,b,keys,comparisons);raise
    return raw,reason,{'rsi':now,'rsi_previous':prev,'rsi_reason':why,'first_event':first,'entry_gate':gate,'previous_daily':previous,'comparison_rows':comparisons}

def _guard(mk,tk,keys,grid,native):
    if not np.isfinite(native).all() or (native<0).any() or (native/17>.5+1e-9).any() or (native.sum(axis=1)/17>1+1e-9).any():raise ValueError('book48 desired capital/stock bound')
    effective={k:np.zeros_like(native) for k in ('s','p','pp')}
    for t in tk:
        j=D.TICKERS.index(t);b=mk.bars['H4'][t];s=native[np.searchsorted(grid,keys[t]),j];validate_bars(b);issues=U.cash_issues44(b,s,t)
        if issues:
            i=issues[0]['bar_index'];raise UnitRefusal48('unpriceable_actual_carry',{'ticker':t,'issues':issues,'decision_key':int(keys[t][i]),'decision_day':str(b.day[i])})
        for label,a in zip(effective,U.effective44(b,s)):effective[label][:,j]=S12.on_grid(grid,keys[t],a,0.)
    for label,a in effective.items():
        if not np.isfinite(a).all() or (abs(a)/17>.5+1e-9).any() or (abs(a).sum(axis=1)/17>1+1e-9).any():raise ValueError('book48 actual '+label+' capital/stock bound')
    return effective

def book_grid48(mk,pt,cache=None):
    if pt.q48_kind not in ('mix','ma','rsi') or pt.o('top')!=3:raise ValueError('book48 descriptor')
    token=('book48',id(mk),pt.name)
    if cache is not None and token in cache:
        old,result=cache[token]
        if old is not mk:raise ValueError('book48 market identity')
        return result
    states=S22.states22(mk,G.BASE,cache);tk=[t for t in D.TICKERS if t in states]
    if not tk:raise ValueError('book48 no own bars')
    for t in tk:validate_bars(mk.bars['H4'][t]);validate_bars(mk.bars['D'][t])
    keys={t:S12.bar_keys(mk.bars['H4'][t]) for t in tk};grid=np.unique(np.concatenate(list(keys.values())))
    core={t:(S47._unit(mk,t,states[t][0]),np.asarray(states[t][1],float)) for t in tk}
    sig,mul=S47._on_grid(tk,keys,grid,core);monthly=review48(mk,pt,cache);h1,p1,gate,order=S47._allocated(sig,mul,grid,monthly)
    new={};original={};events={};reasons={};qualified={}
    for t in tk:
        b=mk.bars['H4'][t];j=D.TICKERS.index(t);ix=np.searchsorted(grid,keys[t]);inpool=(order[ix,:3]==j).any(axis=1)&gate[ix,j]
        if pt.q48_kind=='mix':
            q,m,why=S46.phase_result(mk,G46.make46('G46B',60,50),t,*states[t],cache)
            raw=q;detail={'qualifier':q,'qualifier_reason':why,'original_start':np.asarray(states[t][0],bool)&~np.r_[False,np.asarray(states[t][0],bool)[:-1]]};qualified[t]=q
        else:
            raw,why,detail=_ma_book(mk,t,pt,keys[t]) if pt.q48_kind=='ma' else _rsi_book(mk,t,pt,keys[t],inpool)
            m=S47._mult(mk,t,raw)
        new[t]=(S47._unit(mk,t,raw),m);original[t]=(raw,m);events[t]=detail;reasons[t]=why
    ss,sm=S47._on_grid(tk,keys,grid,new);h2,p2,_,_=S47._allocated(ss,sm,grid,monthly)
    alpha=pt.q48_x/3 if pt.q48_kind=='mix' else .5
    if pt.q48_kind=='mix' and pt.q48_y==0:
        qgrid,_=S47._on_grid(tk,keys,grid,{t:(qualified[t],np.ones(len(qualified[t]))) for t in tk});p2=p1*qgrid;h2=h1&qgrid
    union=h1|h2
    if (union.sum(axis=1)>3).any():raise ValueError('book48 shared top3 union violation')
    native=affine_native48(p1,p2,alpha);effective=_guard(mk,tk,keys,grid,native)
    result={'tickers':tk,'keys':keys,'grid':grid,'held':[h1,h2],'books':[p1,p2],'native':native,'effective':effective,'reviews':[monthly,monthly],'raw':{'core':states,'satellite':original},'original_core':states,'events':events,'reasons':reasons,'book_weights':[1-alpha,alpha]}
    if cache is not None:cache[token]=(mk,result)
    return result

def positions48(mk,pt,cache=None):
    r=book_grid48(mk,pt,cache)
    return {t:r['native'][np.searchsorted(r['grid'],r['keys'][t]),D.TICKERS.index(t)] for t in r['tickers']}
