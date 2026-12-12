"""Pure data-only raw-close/net-cash reference; no file reads or trade returns."""
from dataclasses import dataclass,field
import numpy as np
import cel_dannye as D
import cel_div as DIV

KEY='raw_tr17_43'
VERSION='daily-rebalanced17-old-net-cash-v1'

def ordered_days(values,label):
    days=np.asarray(values,dtype='datetime64[D]')
    if days.ndim!=1 or np.isnat(days).any() or np.any(np.diff(days)<=np.timedelta64(0,'D')):raise ValueError('reference43 bad calendar '+label)
    return days

def check_ohlc(b,label,present=None):
    a=[np.asarray(getattr(b,k),float) for k in ('o','h','l','c')]
    if any(v.ndim!=1 for v in a) or any(v.shape!=a[0].shape for v in a):raise ValueError('reference43 bad price shape '+label)
    if present is not None:a=[v[present] for v in a]
    if any(not (np.isfinite(v)&(v>0)).all() for v in a):raise ValueError('reference43 bad observed prices '+label)
    o,h,l,c=a
    if not ((l<=np.minimum(o,c))&(np.maximum(o,c)<=h)).all():raise ValueError('reference43 bad OHLC '+label)
    if getattr(b,'rc',None) is not None or getattr(b,'ro',None) is not None:raise ValueError('reference43 requires raw prices, not adjusted '+label)

@dataclass
class Reference43:
    days:np.ndarray
    returns:np.ndarray
    valid:np.ndarray
    rate_days:np.ndarray
    rate_values:np.ndarray
    present:np.ndarray
    provenance:dict=field(default_factory=dict)
    cache:dict=field(default_factory=dict)

def reference_arrays(days,close,netdiv,present,rate_days,rate_values):
    days=ordered_days(days,'quotes');close=np.asarray(close,float);netdiv=np.asarray(netdiv,float);present=np.asarray(present,bool)
    shape=(len(days),17)
    if close.shape!=shape or netdiv.shape!=shape or present.shape!=shape:raise ValueError('reference43 requires fixed17 matrices')
    if not (np.isfinite(close[present])&(close[present]>0)).all():raise ValueError('reference43 invalid observed quote')
    if not (np.isfinite(netdiv)&(netdiv>=0)).all():raise ValueError('reference43 invalid accepted cash dividend')
    rd=ordered_days(rate_days,'rate');rv=np.asarray(rate_values,float)
    if rv.ndim!=1 or len(rd)!=len(rv) or np.isinf(rv).any():raise ValueError('reference43 bad rate schedule')
    if (1+rv[np.isfinite(rv)]/365<=0).any():raise ValueError('reference43 invalid calendar growth factor')
    good=present.all(axis=1);valid=np.zeros(len(days),bool);returns=np.full(len(days),np.nan)
    if len(days)>1:
        valid[1:]=good[1:]&good[:-1]
        ix=np.flatnonzero(valid)
        # netdiv is already after tax and in the old price/cash units.
        returns[ix]=((close[ix]+netdiv[ix])/close[ix-1]-1).sum(axis=1)/17
    if not (np.isfinite(returns[valid])&(1+returns[valid]>0)).all():raise ValueError('reference43 invalid total-return interval')
    return Reference43(days.copy(),returns,valid,rd.copy(),rv.copy(),present.copy(),{'version':VERSION,'tickers':list(D.TICKERS),'dividend':'already-net; no second tax/unit multiplier','convention':'daily equal rebalance, not H1 reinvestment'})

def calendar_benchmark(rate_days,rate_values,start,end):
    start,end=np.datetime64(start,'D'),np.datetime64(end,'D')
    if np.isnat(start) or np.isnat(end) or end<start:raise ValueError('reference43 invalid benchmark endpoints')
    dates=np.arange(start+np.timedelta64(1,'D'),end+np.timedelta64(1,'D'),np.timedelta64(1,'D'))
    if not len(dates):return 1.
    ix=np.searchsorted(rate_days,dates,side='right')-1
    if (ix<0).any():return float('nan')
    values=rate_values[ix]
    if not np.isfinite(values).all():return float('nan')
    growth=float(np.prod(1+values/365))
    if not np.isfinite(growth) or growth<=0:raise ValueError('reference43 invalid benchmark growth')
    return growth

def excess_flags(ref,w,q):
    if type(w) is not int or w<=0:raise ValueError('reference43 window')
    key=(w,q)
    if key in ref.cache:return ref.cache[key]
    value=np.full(len(ref.days),np.nan);allowed=np.zeros(len(ref.days),bool);reasons=np.full(len(ref.days),'history',dtype='<U10')
    for i in range(w,len(ref.days)):
        use=slice(i-w+1,i+1)
        if not ref.valid[use].all():reasons[i]='quotes';continue
        benchmark=calendar_benchmark(ref.rate_days,ref.rate_values,ref.days[i-w],ref.days[i])
        if not np.isfinite(benchmark):reasons[i]='rate';continue
        gross=float(np.prod(1+ref.returns[use]));value[i]=gross/benchmark-1
        allowed[i]=value[i]>=q/100;reasons[i]='accepted' if allowed[i] else 'threshold'
    result=(allowed,reasons,value);ref.cache[key]=result
    return result

def validate_cash_book(bundle,cash_market):
    """Cash amounts/dates only: does not equate daily and H1 reinvestment."""
    raw=bundle.mk
    if getattr(bundle,'svod',None) is None or getattr(bundle,'ev',None) is None:raise ValueError('reference43 accepted cash source absent')
    DIV.check_events(raw,bundle.ev)
    for tf,per in raw.bars.items():
        for t,b in per.items():
            if tf not in cash_market.bars or t not in cash_market.bars[tf]:raise ValueError('reference43 supplied cash market lacks raw history '+t+' '+tf)
            h1=raw.bars.get('H1',{}).get(t)
            observed=np.unique(h1.day) if h1 is not None else np.zeros(0,dtype='datetime64[D]')
            coverage=np.isin(b.day,observed) if tf=='D' else None
            check_ohlc(b,t+' '+tf,coverage);cash=cash_market.bars[tf][t];check_ohlc(cash,t+' cash '+tf,coverage)
            if getattr(b,'div',None) is not None:raise ValueError('reference43 base must be raw without cash already attached')
            for key in ('o','h','l','c','day'):
                same=np.array_equal(getattr(b,key),getattr(cash,key),equal_nan=True) if key!='day' else np.array_equal(b.day,cash.day)
                if not same:raise ValueError('reference43 cash market changed raw prices/dates')
            expected=np.zeros(len(b.c));events=bundle.ev.get(t);db=raw.bars['D'].get(t)
            if events is not None and db is not None:
                gaps,ok=DIV.gap_index(db.days,events['cum'].values)
                days=db.days[gaps[ok]];amount=events['dps'].values[ok]*DIV.DIV_NALOG
                first=np.searchsorted(b.day,days,side='left');inside=first<len(b.c)
                inside[inside]=b.day[first[inside]]==days[inside]
                np.add.at(expected,first[inside],amount[inside])
            got=np.zeros(len(b.c)) if cash.div is None else np.asarray(cash.div,float)
            if not np.array_equal(expected,got):raise ValueError('reference43 cash dates/units/tax disagree with old book')

def build_reference(raw,cash_market,rate):
    if rate is None:raise ValueError('reference43 explicit historical rate schedule required; no production fallback')
    if 'D' not in raw.bars or 'H1' not in raw.bars:raise ValueError('reference43 supplied raw D/H1 coverage is missing')
    if not set(raw.bars['D'])<=set(D.TICKERS) or not set(raw.bars['H1'])<=set(D.TICKERS):raise ValueError('reference43 unexpected source ticker')
    days=ordered_days(raw.cal['D'],'global');close=np.full((len(days),17),np.nan);netdiv=np.zeros_like(close);present=np.zeros(close.shape,bool)
    for j,t in enumerate(D.TICKERS):
        b,h1=raw.bars['D'].get(t),raw.bars['H1'].get(t)
        # A missing fixed-universe name remains an unknown column, never mean16.
        if h1 is None or not len(h1.c):continue
        if b is None:raise ValueError('reference43 observed H1 without daily source')
        check_ohlc(b,t+' D',np.isin(b.day,np.unique(h1.day)));check_ohlc(h1,t+' H1')
        own=ordered_days(b.days,t)
        if not np.array_equal(b.day,own) or len(own)!=len(b.c):raise ValueError('reference43 duplicate/missing daily quote')
        if np.any(np.diff(h1.day)<np.timedelta64(0,'D')):raise ValueError('reference43 H1 source order')
        last=np.r_[h1.day[1:]!=h1.day[:-1],True]
        observed=h1.day[last];di=np.searchsorted(own,observed)
        if (di>=len(own)).any() or not np.array_equal(own[di],observed) or not np.array_equal(h1.c[last],b.c[di]):raise ValueError('reference43 observed daily close differs from last raw H1')
        ix=np.searchsorted(days,observed)
        if (ix>=len(days)).any() or not np.array_equal(days[ix],observed):raise ValueError('reference43 global/source calendar mismatch')
        # A finite or ffilled daily value is NOT evidence that H1 quote existed.
        close[ix,j]=b.c[di];present[ix,j]=True
        div=cash_market.bars['D'][t].div
        if div is not None:netdiv[ix,j]=np.asarray(div)[di]
    return reference_arrays(days,close,netdiv,present,rate.index.values,rate.values)

def prepare_reference(bundle,rate=None):
    """Cold path: pure reconstruction from supplied old raw/cash book every time."""
    raw=bundle.mk;rate=raw.rate if rate is None else rate
    if rate is None:raise ValueError('reference43 missing provided rate; no file fallback')
    if raw.rate is None or not np.array_equal(rate.index.values,raw.rate.index.values) or not np.array_equal(rate.values,raw.rate.values,equal_nan=True):raise ValueError('reference43 rate must be the provided raw effective-key-rate schedule, not report kr_diss')
    last=np.datetime64(D.last_day(bundle.mode),'D')
    if any((np.asarray(b.day,dtype='datetime64[D]')>last).any() for per in raw.bars.values() for b in per.values()):raise ValueError('reference43 market exceeds explicit mode bound')
    if (np.asarray(rate.index.values,dtype='datetime64[D]')>last).any():raise ValueError('reference43 rate exceeds explicit mode bound')
    cash=bundle.market('dv');validate_cash_book(bundle,cash)
    ref=build_reference(raw,cash,rate)
    ref.provenance.update(benchmark_rate='raw Market.rate: production D.read_rate(RATE_MACRO,key_rate_cbr/100), same effective-key-rate signal; not report kr_diss',benchmark_formula='product(1+k[a]/365) on calendar (firstClose,lastClose], known asof',cash_policy='old DIV.read_svod unit_mult once, with_dividends(False) tax once; accepted-event absence D0, not coverage certification')
    # Existing and future dataclasses.replace markets inherit the same payload.
    markets=[raw,cash,*getattr(bundle,'_m',{}).values()]
    for market in markets:market.ref={**(market.ref or {}),KEY:ref}
    return ref

def reference_of(market):
    ref=(market.ref or {}).get(KEY)
    if not isinstance(ref,Reference43):raise ValueError('reference43 not prepared from global raw17 cash book')
    return ref
