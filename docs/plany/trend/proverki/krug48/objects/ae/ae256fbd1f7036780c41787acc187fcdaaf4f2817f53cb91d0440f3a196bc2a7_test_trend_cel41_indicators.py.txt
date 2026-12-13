"""Independent known answers and deliberate formula mutants, no market inputs."""
from types import SimpleNamespace
import math
import numpy as np
import pytest
import oracle41 as O
import cel_sel41 as S
import cel_grid41 as G
from test_trend_cel import caught


def db(o,c=None):
    o=np.asarray(o,float);c=o.copy() if c is None else np.asarray(c,float)
    return SimpleNamespace(o=o,c=c,h=np.maximum(o,c)*1.01,l=np.minimum(o,c)*.99)


def as_nan(values):return np.array([np.nan if x is None else x for x in values])


def check_rsi():
    for w in (14,28):
        delta=np.r_[np.full(w//2,1.5),np.full(w//2,-1.),2.,-3.,np.tile([1.,-2.,4.],30)]
        c=np.r_[100,100+np.cumsum(delta)]
        expected=as_nan(O.rsi(c,w));actual=S.rsi_wilder(c,w)
        assert np.allclose(actual,expected,equal_nan=True,atol=1e-12)
        assert np.isnan(actual[:w]).all() and actual[w]==60.
        for vector,value in ((100+np.arange(100),100.),(200-np.arange(100),0.),(np.full(100,100.),50.)):
            v=S.rsi_wilder(vector,w)
            assert np.isnan(v[:w]).all() and np.all(v[w:]==value)
        assert np.isnan(S.rsi_wilder(c[:w],w)).all()


def test_rsi_seed_wilder_gain_loss_flat_and_full_history():check_rsi()


def test_rsi_sma_or_lost_first_delta_seed_mutants_caught(monkeypatch):
    def sma(c,w):
        delta=np.diff(c);out=np.full(len(c),np.nan)
        for i in range(w,len(c)):
            a=delta[i-w:i];gain=np.maximum(a,0).mean();loss=np.maximum(-a,0).mean()
            out[i]=100*gain/(gain+loss) if gain+loss else 50.
        return out
    real=S.rsi_wilder
    def missing_delta(c,w):
        delta=np.r_[0.,np.diff(c)];out=np.full(len(c),np.nan)
        gain=np.maximum(delta[:w],0).mean();loss=np.maximum(-delta[:w],0).mean()
        for i in range(w,len(c)):
            if i>w:gain,loss=((w-1)*gain+max(delta[i],0))/w,((w-1)*loss+max(-delta[i],0))/w
            out[i]=100*gain/(gain+loss) if gain+loss else 50.
        return out
    for fn in (sma,missing_delta,lambda c,w:np.r_[real(c,w)[1:],np.nan]):
        with monkeypatch.context() as m:
            m.setattr(S,'rsi_wilder',fn);assert caught(check_rsi)


def accel_vector(w,a,b,c):
    return np.r_[np.linspace(a,b,w+1),np.linspace(b,c,w+1)[1:]]


def check_acceleration():
    for w in (21,42):
        c=accel_vector(w,100,110,123.2)
        new,old,a=S.acceleration(c,w);expected=O.acceleration(c,w)
        assert np.isnan(a[:2*w]).all()
        assert new[-1]==pytest.approx(.12) and old[-1]==pytest.approx(.1) and a[-1]==pytest.approx(.02)
        assert a[-1]==pytest.approx(expected[-1][2])
        assert np.isnan(S.acceleration(c[:-1],w)[2]).all()
        for values,q,want in (((100,110,121),0,True),((100,90,90),0,False),
                              ((100,120,132),0,False),((100,100,101),2,False),((100,100,102),2,True)):
            c=accel_vector(w,*values);allow,why,_=S.daily_flags(db(c),G.make41('G41B',w,q))
            assert bool(allow[-1])==want,(w,values,q)


def test_acceleration_two_nonoverlap_windows_strict_new_positive_and_units():check_acceleration()


def test_accel_same_old_window_absolute_a_and_threshold_units_mutants(monkeypatch):
    real=S.acceleration;flags=S.daily_flags
    for variant in ('same','abs','units'):
        with monkeypatch.context() as m:
            if variant=='same':m.setattr(S,'acceleration',lambda c,w:(real(c,w)[0],real(c,w)[0],np.zeros(len(c))))
            elif variant=='abs':m.setattr(S,'acceleration',lambda c,w:(real(c,w)[0],real(c,w)[1],abs(real(c,w)[2])))
            else:
                def wrong(d,p):
                    a,b,v=real(d.c,p.q41_x);ok=np.isfinite(v)&(a>0)&(v>=p.q41_y/10000)
                    return ok,np.full(len(v),'bad'),v
                m.setattr(S,'daily_flags',wrong)
            assert caught(check_acceleration)


def check_intraday():
    for length in (21,63):
        o=np.full(length+5,100.);c=np.full(length+5,101.)
        actual=S.mean_log_co(o,c,length)
        assert np.isnan(actual[:length-1]).all()
        assert np.allclose(actual[length-1:],math.log(1.01),rtol=0,atol=1e-15)
        assert np.allclose(actual,as_nan(O.mean_log_co(o,c,length)),equal_nan=True)
        scale=np.arange(len(c))+1
        assert np.allclose(actual,S.mean_log_co(o*scale,c*scale,length),equal_nan=True)
        for level,want in ((-.001,False),(0.,True),(.001,True)):
            c=o*np.exp(level);allowed,_,_=S.daily_flags(db(o,c),G.make41('G41C',length,0))
            assert bool(allowed[-1])==want
        o=100*2.**np.arange(length+5);c=o*np.exp(-.001)
        assert not S.daily_flags(db(o,c),G.make41('G41C',length,0))[0][-1]
        assert not S.daily_flags(db(np.full(length,100.),np.full(length,100*np.exp(.001))),G.make41('G41C',length,5))[0][:length-1].any()


def test_intraday_log_co_full_window_common_scaling_and_signed_pressure():check_intraday()


def test_close_close_partial_mean_and_wrong_q5_units_mutants(monkeypatch):
    real=S.mean_log_co
    def closeclose(o,c,w):return real(np.r_[c[0],c[:-1]],c,w)
    def partial(o,c,w):
        x=np.log(np.asarray(c)/o)
        return np.array([x[max(0,i-w+1):i+1].mean() for i in range(len(x))])
    for fn in (closeclose,partial):
        with monkeypatch.context() as m:
            m.setattr(S,'mean_log_co',fn);assert caught(check_intraday)
    p=G.make41('G41C',21,5);b=db(np.ones(30)*100,np.ones(30)*100*np.exp(.001))
    assert S.daily_flags(b,p)[0][-1]
    assert not (math.log(b.c[-1]/b.o[-1])>=p.q41_y/100)  # wrong units materially differ.


def test_wrong_intraday_q5_divisor_explicit_in_memory_mutation(monkeypatch):
    def check():
        p=G.make41('G41C',21,5);b=db(np.ones(30)*100,np.ones(30)*100*np.exp(.001))
        assert S.daily_flags(b,p)[0][-1]
    check()
    def bad(b,p):
        v=S.mean_log_co(b.o,b.c,p.q41_x);ok=np.isfinite(v)&(v>=p.q41_y/100)
        return ok,np.full(len(v),'bad'),v
    monkeypatch.setattr(S,'daily_flags',bad)
    assert caught(check)


def test_exact_thresholds_and_zero_new_return_without_epsilon(monkeypatch):
    b=db(np.ones(4)*100)
    for fam,(_,ws,qs) in G.SPECS.items():
        for q in qs:
            p=G.make41(fam,ws[0],q);threshold=q/(100 if fam=='G41B' else 10000 if fam=='G41C' else 1)
            values=np.array([np.nextafter(threshold,-np.inf),threshold,np.nextafter(threshold,np.inf),np.nan])
            if fam=='G41A':monkeypatch.setattr(S,'rsi_wilder',lambda *a,v=values:v)
            elif fam=='G41B':monkeypatch.setattr(S,'acceleration',lambda *a,v=values:(np.ones(4),np.zeros(4),v))
            else:monkeypatch.setattr(S,'mean_log_co',lambda *a,v=values:v)
            allowed,_,_=S.daily_flags(b,p)
            assert allowed.tolist()==[False,True,True,False]
    monkeypatch.setattr(S,'acceleration',lambda *a:(np.zeros(4),np.full(4,-1.),np.ones(4)))
    assert not S.daily_flags(b,G.make41('G41B',21,0))[0].any()


@pytest.mark.parametrize('bad',[0.,-1.,np.nan,np.inf])
def test_bad_positive_price_contract_fails_not_clamp_or_skip(bad):
    c=np.ones(130)*100;c[5]=bad
    for fn,args in ((S.rsi_wilder,(c,14)),(S.acceleration,(c,21)),(S.mean_log_co,(np.ones(130),c,21))):
        with pytest.raises(ValueError):fn(*args)
    for p in G.dv_points():
        b=db(np.ones(130)*100);b.o[5]=bad
        with pytest.raises(ValueError):S.daily_flags(b,p)


def test_malformed_ohlc_rejected_even_when_target_indicator_uses_only_close():
    for field,value in (('h',90.),('l',110.),('o',120.)):
        for p in G.dv_points():
            b=db(np.ones(130)*100);getattr(b,field)[5]=value
            with pytest.raises(ValueError):S.daily_flags(b,p)
