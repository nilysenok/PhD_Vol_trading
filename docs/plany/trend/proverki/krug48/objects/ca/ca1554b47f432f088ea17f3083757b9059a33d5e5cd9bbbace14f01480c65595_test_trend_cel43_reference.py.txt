"""Independent fixed17 cash/reference/calendar known answers and mutations."""
import copy
from datetime import date
from types import SimpleNamespace
import numpy as np,pandas as pd,pytest
import cel_ref43 as REF
import cel_grid43 as G
import cel_sel43 as S
import cel_div as DIV
import cel_run9 as R9
import cel_dannye as D
import oracle43 as O
from test_trend_cel import caught


def arrays(days=None):
    days=np.array(['2020-01-03','2020-01-06','2020-01-07','2020-01-08'],dtype='datetime64[D]') if days is None else days
    close=np.full((len(days),17),100.);cash=np.zeros_like(close);present=np.ones_like(close,bool)
    return days,close,cash,present


def reference(days,c,d,p,rate_days=None,rate_values=None):
    rd=np.array(['2019-12-01'],dtype='datetime64[D]') if rate_days is None else rate_days
    rv=np.array([0.]) if rate_values is None else rate_values
    return REF.reference_arrays(days,c,d,p,rd,rv)


def check_cash():
    days,c,d,p=arrays();c[1:]=90;d[1]=10
    r=reference(days,c,d,p)
    assert r.returns[1]==pytest.approx(0.,abs=1e-14)
    assert REF.excess_flags(r,1,0)[0][1]
    d[1]=10*.87;r=reference(days,c,d,p)
    assert r.returns[1]==pytest.approx(-.013)
    c[1:]=100;d[:]=0;d[1,0]=17
    assert reference(days,c,d,p).returns[1]==pytest.approx(.01)


def test_net_cash_price_gap_fixed17_and_no_second_tax_mutations(monkeypatch):
    check_cash();real=REF.reference_arrays
    for mut in ('zero','twice','tax','mean16','adjusted'):
        def wrong(days,c,d,p,rd,rv,mut=mut):
            d=d.copy();c=c.copy()
            if mut=='zero':d[:]=0
            if mut=='twice':d*=2
            if mut=='tax':d*=.87
            if mut=='adjusted':c[1:]+=d[1:]
            got=real(days,c,d,p,rd,rv)
            if mut=='mean16':got.returns*=17/16
            return got
        with monkeypatch.context() as m:
            m.setattr(REF,'reference_arrays',wrong);assert caught(check_cash)


def test_missing_endpoint_invalidates_both_adjacent_intervals_and_full_window():
    days,c,d,p=arrays();p[1,16]=False;c[1,16]=np.nan
    r=reference(days,c,d,p)
    assert r.valid.tolist()==[False,False,False,True]
    assert not REF.excess_flags(r,2,0)[0].any()
    assert REF.excess_flags(r,1,0)[0].tolist()==[False,False,False,True]
    for bad in (0,-1,np.nan,np.inf):
        cc=c.copy();cc[2,0]=bad
        with pytest.raises(ValueError):reference(days,cc,d,p)
    with pytest.raises(ValueError):reference(days,c[:,:16],d[:,:16],p[:,:16])
    for bad in (-1,np.nan,np.inf):
        dd=d.copy();dd[2,0]=bad
        with pytest.raises(ValueError):reference(days,c,dd,p)


def check_calendar():
    days,c,d,p=arrays();c[1:]=np.array([110,99,108.9])[:,None]
    rd=np.array(['2020-01-03','2020-01-05','2020-01-07'],dtype='datetime64[D]');rv=np.array([.365,.73,.1825])
    r=reference(days,c,d,p,rd,rv);a,why,x=REF.excess_flags(r,2,0)
    benchmark=(1+.365/365)*(1+.73/365)**2*(1+.1825/365)
    assert REF.calendar_benchmark(rd,rv,days[0],days[2])==pytest.approx(benchmark)
    assert x[2]==pytest.approx((1.1*.9)/benchmark-1)
    rates={date(2020,1,3):.365,date(2020,1,5):.73,date(2020,1,7):.1825}
    assert benchmark==pytest.approx(O.calendar_interest(rates,date(2020,1,3),date(2020,1,7)))
    assert np.isnan(x[:2]).all() and why[1]=='history'
    assert np.isnan(REF.calendar_benchmark(rd[1:],rv[1:],days[0],days[2]))
    zero=reference(days,np.full_like(c,100.),d,p)
    assert REF.excess_flags(zero,2,0)[0][2] and not REF.excess_flags(zero,2,2)[0][2]


def test_calendar_asof_weekend_product_full_history_and_mutations(monkeypatch):
    check_calendar();real=REF.calendar_benchmark
    for mut in ('252','future','sum'):
        def wrong(rd,rv,start,end,mut=mut):
            if mut=='252':return real(rd,rv*365/252,start,end)
            if mut=='future':return real(rd-np.timedelta64(2,'D'),rv,start,end)
            return 1+sum(rv)/365
        with monkeypatch.context() as m:
            m.setattr(REF,'calendar_benchmark',wrong);assert caught(check_calendar)


def test_excess_product_not_sum_and_no_partial_window_or_strict_threshold_mutants(monkeypatch):
    real=REF.excess_flags
    def check():
        days,c,d,p=arrays();c[1:]=np.array([110,99,108.9])[:,None]
        r=reference(days,c,d,p);a,why,x=REF.excess_flags(r,2,0)
        assert x[2]==pytest.approx(-.01) and np.isnan(x[:2]).all()
        z=reference(days,np.full_like(c,100.),d,p)
        assert REF.excess_flags(z,2,0)[0][2]
    check()
    for kind in ('sum','partial','strict'):
        def wrong(ref,w,q,kind=kind):
            a,why,x=[v.copy() for v in real(ref,w,q)]
            if kind=='sum':
                for i in range(w,len(x)):x[i]=ref.returns[i-w+1:i+1].sum()
            if kind=='partial':x[w-1]=0
            if kind=='strict':a=x>q/100
            return a,why,x
        with monkeypatch.context() as m:
            m.setattr(REF,'excess_flags',wrong);assert caught(check)


def bundle43(n=145,rate=.001,cash=True):
    from test_trend_cel40_time import from_hourly,hourly40
    h,days=hourly40(n)
    h=pd.concat([h.assign(ticker=t) for t in D.TICKERS],ignore_index=True)
    mk=from_hourly(h);mk.rate[:]=rate
    data=[('VTBR',days[120],.00002*5000,days[100],1,1)] if cash else []
    # DPS is already in read_svod units; multiplication must never recur.
    return R9.Bundle(mk,'razrabotka',pd.DataFrame(data,columns=DIV.COLS))


def test_prepare_raw_dv_exd_same_reference_cash_dates_units_and_rebuild_no_io(monkeypatch):
    b=bundle43();exd=b.market('exd')
    def forbidden(*a,**kw):raise AssertionError('production IO forbidden in pure reference')
    monkeypatch.setattr(DIV,'read_svod',forbidden);monkeypatch.setattr(D,'read_rate',forbidden)
    r=REF.prepare_reference(b)
    assert REF.reference_of(b.mk) is REF.reference_of(b.market('dv')) is REF.reference_of(exd) is r
    ix=np.flatnonzero(b.market('dv').bars['D']['VTBR'].div)
    assert len(ix)==1
    raw=b.mk.bars['D']['VTBR'];i=int(ix[0]);cash=.00002*5000*.87
    assert b.market('dv').bars['D']['VTBR'].div[i]==cash
    expected=(raw.c[i]/raw.c[i-1]-1)+cash/raw.c[i-1]/17
    assert r.returns[i]==pytest.approx(expected)
    fresh=REF.prepare_reference(b);assert fresh is not r
    assert np.array_equal(fresh.returns,r.returns,equal_nan=True)
    other=bundle43(rate=.8,cash=False);r2=REF.prepare_reference(other)
    assert not np.array_equal(r.rate_values,r2.rate_values)
    assert REF.reference_of(b.mk) is fresh and REF.reference_of(other.mk) is r2
    with pytest.raises(ValueError):REF.prepare_reference(b,b.mk.rate*.5)
    broken=copy.deepcopy(b);broken.svod=None
    with pytest.raises(ValueError):REF.prepare_reference(broken)
    broken=copy.deepcopy(b);broken.market('dv').bars['D']['VTBR'].div[i]*=.87
    with pytest.raises(ValueError):REF.prepare_reference(broken)


def test_builder_daily_ffill_is_not_h1_coverage_and_no_single_name_proxy():
    b=bundle43(cash=False);ticker=D.TICKERS[-1];bars=b.mk.bars['H1'][ticker];day=bars.days[80]
    # Leave complete finite daily quotes: no H1 on day80 must still invalidate both intervals.
    keep=bars.day!=day
    for k in ('day','o','h','l','c','didx'):
        setattr(bars,k,getattr(bars,k)[keep])
    r=REF.prepare_reference(b)
    assert not r.present[80,16] and not r.valid[80:82].any()
    assert not REF.excess_flags(r,63,0)[0][100]
    b=bundle43(cash=False);del b.mk.bars['H1'][ticker]
    r=REF.prepare_reference(b);assert not r.present[:,16].any() and not r.valid.any()


def test_global_previous_close_not_previous_own_sparse_ticker_day_and_frozen_episode():
    days=np.datetime64('2020-01-01')+np.arange(150);c=np.full((150,17),100.);d=np.zeros_like(c);p=np.ones_like(c,bool)
    c[70:]=110;r=reference(days,c,d,p)
    # Own ticker's last quote is day60; global index must use day70 at phase start71.
    mk=SimpleNamespace(ref={REF.KEY:r},bars={'D':{'AFLT':SimpleNamespace(days=days[:61])},
         'H4':{'AFLT':SimpleNamespace(day=days[[1,2,71,72,73,74]])}})
    pt=G.make43('G43A',63,2);base=np.array([1,1,0,1,1,1],bool);m=np.array([.5,.5,.5,.25,.25,.5])
    q,mm,_=S.phase_result(mk,pt,'AFLT',base,m)
    assert q.tolist()==[False,False,False,True,True,True] and np.array_equal(mm,m)
    # Rejected first phase stays rejected even though the feature later improves.
    mk.bars['H4']['AFLT'].day=days[[1,2,71,72,73,74]];base[:]=True
    q,mm,_=S.phase_result(mk,pt,'AFLT',base,m);assert not q.any()

