"""Frozen-level close-only retest automaton and irreversible timeout."""
from types import SimpleNamespace
import numpy as np,pytest
import oracle42 as O
import cel_sel42 as S
import cel_grid42 as G
from test_trend_cel import caught


def check_retest():
    for timeout in (5,10):
        for pct in (1,2):
            dip=100*(1-pct/100)
            examples=[([1,1,1],[100,100.1,101],[0,0,1],[0,0,0]),
                      ([1,1,1],[100,dip,99.9],[0,0,1],[0,0,0]),
                      ([1,1,1,1,0],[100,dip,100,95,100],[0,0,1,2,3],[0,0,1,1,0]),
                      ([0,0,1,1,1],[90,90,100,dip,100],[0,0,0,0,0],[0,0,0,0,1]),
                      ([1],[100],[100],[0]),
                      ([1,1,1],[100,dip,100],[100,100+timeout,100+timeout],[0,0,1]),
                      ([1,1,1,1,1],[100,dip,100,dip,100],[0,timeout,timeout+1,timeout+2,timeout+3],[0,0,0,0,0]),
                      ([1,1,0,1,1],[100,dip,100,100,100],[0,0,0,1,1],[0,0,0,0,0])]
            for b,c,ss,want in examples:
                m=np.full(len(b),.5);got,mp,why=S.retest(b,m,c,ss,timeout,pct)
                expected=O.retest(b,m,c,ss,timeout,pct)
                assert got.tolist()==want and got.tolist()==expected[0]
                assert np.array_equal(mp,m) and not np.shares_memory(mp,m)
                assert not got[0]
            # Just above the dip level and just below the reclaim level do not qualify.
            assert not S.retest([1,1,1],[.5]*3,[100,np.nextafter(dip,np.inf),100],[0,0,1],timeout,pct)[0].any()
            assert not S.retest([1,1,1],[.5]*3,[100,dip,np.nextafter(100.,-np.inf)],[0,0,1],timeout,pct)[0].any()


def test_retest_dip_reclaim_bounds_middle_day_first_history_timeout_and_reset():check_retest()


def test_t0_entry_retroactive_timeout_and_reset_multiplier_mutations_caught(monkeypatch):
    real=S.retest
    for kind in ('t0','retroactive','early_timeout','late_timeout','mf'):
        def wrong(b,m,c,ss,t,p,kind=kind):
            shift=-1 if kind=='early_timeout' else 1 if kind=='late_timeout' else 0
            q,mp,why=real(b,m,c,ss,t+shift,p)
            if kind=='t0':q[0]=bool(b[0])
            if kind=='retroactive' and q.any():q[:np.flatnonzero(q)[0]]=np.asarray(b,bool)[:np.flatnonzero(q)[0]]
            if kind=='mf':mp=np.ones(len(m))
            return q,mp,why
        with monkeypatch.context() as x:
            x.setattr(S,'retest',wrong);assert caught(check_retest)


def close_only_market(c):
    days=np.array(['2020-01-02','2020-01-03'],dtype='datetime64[D]')
    c=np.array(c,float);o=np.full(3,100.);h=np.maximum(o,c)+2;l=np.minimum(o,c)-2
    daily=SimpleNamespace(days=days,o=np.ones(2)*100,c=np.ones(2)*100,h=np.ones(2)*102,l=np.ones(2)*98)
    bars=SimpleNamespace(o=o,h=h,l=l,c=c,day=days[[0,0,1]],didx=np.array([0,0,1]),days=days)
    return SimpleNamespace(bars={'D':{'AFLT':daily},'H4':{'AFLT':bars}})


def check_close_only():
    p=G.make42('G42C',5,1)
    for close in ([100,100.1,100.2],[100,99,99.9]):
        mk=close_only_market(close)
        q,m,why=S.phase_result(mk,p,'AFLT',np.ones(3,bool),np.full(3,.5),{})
        assert not q.any() and np.all(m==.5)
    mk=close_only_market([100,99,100]);q,m,why=S.phase_result(mk,p,'AFLT',[1,1,1],[.5]*3,{})
    assert q.tolist()==[False,False,True]


def test_phase_api_uses_only_closes_not_current_or_future_high_low(monkeypatch):
    check_close_only();real=S.phase_result
    def wrong(mk,p,t,b,m,cache=None):
        bars=mk.bars['H4'][t];fake=bars.c.copy();fake[1]=bars.l[1];fake[2]=bars.h[2]
        return S.retest(b,m,fake,bars.didx,p.q42_x,p.q42_y)
    monkeypatch.setattr(S,'phase_result',wrong);assert caught(check_close_only)


def test_timeout_never_reenters_same_phase_but_new_original_phase_can_rearm(monkeypatch):
    b=[1,1,1,1,1,0,1,1,1];c=[100,99,100,99,100,100,100,99,100];ss=[0,5,6,7,8,9,10,10,11]
    q,m,why=S.retest(b,[.5]*9,c,ss,5,1)
    assert q.tolist()==[False]*8+[True] and why[2]=='timeout'
    assert all(why[i]=='timeout' for i in (2,3,4))


@pytest.mark.parametrize('bad',[0.,-1.,np.nan,np.inf])
def test_retest_bad_close_rejected_not_silently_skipped(bad):
    with pytest.raises(ValueError):S.retest([1,1],[.5,.5],[100,bad],[0,1],5,1)
