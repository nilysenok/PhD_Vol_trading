"""Independent closed-calendar-week and original-phase-start known answers."""
from datetime import date,timedelta
from types import SimpleNamespace
import numpy as np,pandas as pd,pytest
import oracle42 as O
import cel_sel42 as S
import cel_grid42 as G
from test_trend_cel import caught


def week_source(high=None,low=None,omit=()):
    high=[10,11,12,12,14,15] if high is None else high
    low=[1,2,3,4,3,4] if low is None else low
    days=[];o=[];h=[];l=[];c=[]
    for i,(hh,ll) in enumerate(zip(high,low)):
        if i in omit:continue
        for offset in (0,4,6):
            days.append(date(2020,1,6)+timedelta(days=7*i+offset))
            o.append((hh+ll)/2);h.append(hh);l.append(ll);c.append((hh+ll)/2)
    return np.array(days,dtype='datetime64[D]'),np.array(o),np.array(h),np.array(l),np.array(c)


def check_weekly():
    days,o,h,l,c=week_source();w=S.weekly_ohlc(days,o,h,l,c)
    aggregate,first=O.weekly([pd.Timestamp(d).date() for d in days],o,h,l,c)
    assert str(w['sunday'][0])=='2020-01-19'  # First week physically discarded.
    assert len(w['sunday'])==5 and np.all(w['present'])
    for i,day in enumerate(w['sunday']):
        expected=aggregate[pd.Timestamp(day).date()]
        assert [w[k][i] for k in ('o','h','l','c')]==expected
    for signal in pd.date_range('2020-01-17','2020-02-16'):
        for width in (2,4):
            for q in (50,75):
                expected=O.weekly_allowed(aggregate,first,signal.date(),width,q)[0]
                assert S.weekly_admission(w,signal,width,q)[0]==expected
    assert S.weekly_admission(w,'2020-02-17',4,50)[0]
    assert not S.weekly_admission(w,'2020-02-17',4,75)[0]
    assert S.weekly_admission(w,'2020-02-03',2,50)[2]==1
    assert not S.weekly_admission(w,'2020-02-03',2,75)[0]


def test_closed_weeks_conservative_first_week_strict_higher_ranges_and_integer_thresholds():
    check_weekly()
    days,o,h,l,c=week_source([10,11,12,13,13,15],[1,2,3,4,5,6])
    w=S.weekly_ohlc(days,o,h,l,c)
    assert S.weekly_admission(w,'2020-02-17',4,75)==(True,'accepted',3)
    for equal in ('high','low'):
        hi=[10,11,12,13];lo=[1,2,3,4]
        if equal=='high':hi[-1]=hi[-2]
        else:lo[-1]=lo[-2]
        d,o,h,l,c=week_source(hi,lo);w=S.weekly_ohlc(d,o,h,l,c)
        assert S.weekly_admission(w,'2020-02-03',2,75)[2]==1


def check_empty_week():
    d,o,h,l,c=week_source(omit=(3,));w=S.weekly_ohlc(d,o,h,l,c)
    assert len(w['sunday'])==5 and (~w['present']).sum()==1
    assert S.weekly_admission(w,'2020-02-17',4,50)==(False,'history',None)


def test_empty_week_is_not_compressed_and_mutant_caught(monkeypatch):
    check_empty_week();real=S.weekly_ohlc
    def compressed(*args):
        w=real(*args);return {k:v[w['present']] for k,v in w.items()}
    monkeypatch.setattr(S,'weekly_ohlc',compressed);assert caught(check_empty_week)


def test_current_week_or_high_substituted_for_low_mutants_caught(monkeypatch):
    real=S.weekly_admission
    for mutant in ('current','low','equal_high'):
        def wrong(w,day,n,q,mutant=mutant):
            if mutant=='current':return real(w,np.datetime64(day,'D')+np.timedelta64(7,'D'),n,q)
            if mutant=='equal_high':
                result=real(w,day,n,q)
                if result[2] is None:return result
                end=np.searchsorted(w['sunday'],np.datetime64(day,'D'),side='left')-1
                high,low=w['h'][end-n:end+1],w['l'][end-n:end+1]
                count=int(((high[1:]>=high[:-1])&(low[1:]>low[:-1])).sum())
                ok=100*count>=q*n
                return ok,('accepted' if ok else 'threshold'),count
            return real({**w,'l':w['h'].copy()},day,n,q)
        with monkeypatch.context() as m:
            m.setattr(S,'weekly_admission',wrong);assert caught(check_weekly)


def test_monday_phase_sees_sunday_but_friday_does_not_and_no_extra_day_lag():
    d,o,h,l,c=week_source([10,11,12,13],[1,2,3,4]);w=S.weekly_ohlc(d,o,h,l,c)
    assert not S.weekly_admission(w,'2020-01-31',2,50)[0]
    assert not S.weekly_admission(w,'2020-02-02',2,50)[0]
    assert S.weekly_admission(w,'2020-02-03',2,50)[0]
    # Full phase API uses current signal day for weekly labels, not previous-day flags.
    daily=SimpleNamespace(days=d,o=o,h=h,l=l,c=c)
    mk=SimpleNamespace(bars={'D':{'AFLT':daily},'H4':{'AFLT':SimpleNamespace(day=np.array(['2020-02-03'],dtype='datetime64[D]'))}})
    q,m,why=S.phase_result(mk,G.make42('G42A',2,50),'AFLT',[True],[.5],{})
    assert q.tolist()==[True] and m.tolist()==[.5]
    d2,o2,h2,l2,c2=week_source([10,11,12,1],[1,2,3,.1])
    assert S.weekly_admission(S.weekly_ohlc(d2,o2,h2,l2,c2),'2020-01-31',2,50)==S.weekly_admission(w,'2020-01-31',2,50)


def churn_vectors():
    days=np.datetime64('2020-01-01')+np.arange(65)
    b=np.array([1,1,0,1,1,1,0,1],bool);bd=days[[60,60,60,60,61,61,62,62]]
    return days,b,bd


def test_counts_original_phases_first_bar_multiple_starts_and_no_overnight_reset():
    days,b,bd=churn_vectors();counts=S.phase_counts(b,bd,days)
    assert counts[60:63].tolist()==[2,0,1] and counts.sum()==3
    expected=O.phase_counts(b,[pd.Timestamp(x).date() for x in bd],[pd.Timestamp(x).date() for x in days])
    assert counts.tolist()==list(expected.values())
    for width in (20,60):
        for k in (2,4):
            flags,reasons,value=S.churn_flags(counts,width,k)
            assert np.isnan(value[:width-1]).all() and value[62]==3
            assert bool(flags[62])==(k>=3)
    for bad in (np.array([.5,1.]),np.array([-1,0])):
        with pytest.raises(ValueError):S.churn_flags(bad,20,2)


def check_churn_source():
    days=np.datetime64('2020-01-01')+np.arange(65);bd=np.repeat(days,6)
    base=np.zeros(len(bd),bool)
    base[60*6+np.array([0,2,4])]=True  # Three historical starts, even if filtered/rejected.
    base[61*6+np.array([0,2,4])]=True  # Current-day earlier starts still excluded today.
    mult=np.tile([.1,.5,1.],len(base)//3)
    c=np.ones(len(days))*100;db=SimpleNamespace(days=days,o=c,h=c+1,l=c-1,c=c)
    mk=SimpleNamespace(bars={'D':{'AFLT':db},'H4':{'AFLT':SimpleNamespace(day=bd)}})
    p=G.make42('G42B',20,2);q,m,why=S.phase_result(mk,p,'AFLT',base,mult,{})
    assert q[60*6+np.array([0,2,4])].all()  # Today's3 starts must not reject one another.
    assert not q[61*6:62*6].any() and np.array_equal(m,mult)
    counts=S.phase_counts(base,bd,days);assert counts[60]==counts[61]==3
    # Changing current/future base starts cannot change a first decision today.
    before=q[61*6];changed=base.copy();changed[61*6+1:]=True
    assert S.phase_result(mk,p,'AFLT',changed,mult,{})[0][61*6]==before


def test_churn_uses_unfiltered_starts_not_result_weight_or_monthly_entries(monkeypatch):
    check_churn_source();real=S.phase_counts
    with monkeypatch.context() as m:
        m.setattr(S,'phase_counts',lambda b,bd,dd:np.zeros(len(dd),dtype=np.int64))
        assert caught(check_churn_source)
    past=S.episode_filter
    with monkeypatch.context() as m:
        m.setattr(S,'episode_filter',lambda b,m,bd,dd,a,r:past(b,m,bd+np.timedelta64(1,'D'),dd,a,r))
        assert caught(check_churn_source)
