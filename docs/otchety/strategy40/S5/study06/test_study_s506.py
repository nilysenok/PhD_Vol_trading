from datetime import timedelta
from fractions import Fraction as Q
import math
from types import SimpleNamespace
import pytest
import pandas as pd

from study06 import runner
from study06.flow import flat,stage,DENOM
from study06.signs import signature
from study06.graph import verify
from study06.paths import complete,derive,summary,category
from s506.coverage import matched,memberships,LABELS
from s506.test_calendar_s506 import D,event
from s506.test_groups_s506 import example
from s506.schema import NAMES
from s506.matrix02 import CODE
from conditional.schedule05 import address
from study.summary import front
from study05.quota import study_limit,total_previous,release_limit,MIB


def test_source_and_closed_modes():
    assert len(runner.TABLES)==35
    for mode,num in [('cash','02'),('matrix','01'),('R','01'),('positive','03')]:
        with pytest.raises(ValueError):
            runner.journal(mode,num)
    assert runner.code()['matrix02']['sources']==CODE


def test_confirmed_and_censored_paths():
    first=pd.Timestamp(address(D,1))
    f=event(3).f
    known=derive(f,D,'IRAO',first)
    assert known['prev_minutes']==known['opening_minutes']==0
    assert known['same_p']==known['same_o']==1
    entry=pd.Timestamp(address(D,14))
    for sale in [None,address(D,45)]:
        target=pd.Timestamp(sale) if sale else pd.NaT
        axis=pd.DatetimeIndex([entry,entry+timedelta(minutes=10)]+([target] if sale else []))
        t=SimpleNamespace(vhod=entry,vyhod=target,cena_vhoda=101.,cena_vyhoda=102. if sale else None)
        v=complete(known,t,axis,2)
        assert v['before']==pytest.approx(math.log(101./99.75))
        if sale:
            assert v['holding']==pytest.approx(math.log(102./101.))
            assert v['missed']==29 and v['hold_minutes']==310
        else:
            assert v['holding'] is v['hold_minutes'] is v['missed'] is None
            assert category(address(D,45),t.vyhod)=='RIGHT_EDGE'


def test_equal_prices_at_distinct_times():
    first=address(D,1)-timedelta(minutes=40)
    extra=((first,99.625,100.,99.,99.625,1.),(address(D-timedelta(days=1),51),99.75,100.,99.5,99.75,1.))
    x=derive(event(3,extra=extra).f,D,'IRAO',first)
    assert x['same_o']==x['same_p']==1
    assert x['opening_minutes']==x['prev_minutes']==40
    assert x['pre_open']==x['closing']==0


def test_diagnostics_follow_approved_groups():
    for s in [*[event(i) for i in range(17)],event(6,edits=[(10,dict(high=100))]),
              event(0,edits=[(i,dict(high=100.25)) for i in range(7,11)])]:
        allowed={label:k for label,k,*_ in memberships(s)}
        assert allowed=={key:DENOM[key] for key in LABELS if DENOM[key] in s.decisions and not stage(s,key)}


def test_numerical_signs():
    rows=example()
    nil=flat(matched('A_T',[]))
    zero=flat(matched('A_T',rows))
    assert signature(SimpleNamespace(**nil))=='absent'
    assert signature(SimpleNamespace(**zero))=='000'
    for k in ('prefix','within','sign','agreement','contrast'):
        corrupt=dict(zero)
        corrupt[k]='["1","0"]' if k in ('prefix','within') else -1
        with pytest.raises(ValueError):
            signature(SimpleNamespace(**corrupt))


def test_cohort_budget():
    def terminal(used,prior):
        return dict(event='SUCCESS',calls=0,charged=used*MIB,total=(used+prior)*MIB)
    full=[terminal(16,0),terminal(16,16),terminal(16,32)]
    assert release_limit(full,14*MIB,2*MIB,3)==64*MIB
    with pytest.raises(ValueError,match='study quota'):
        study_limit(total_previous(full),1)
    with pytest.raises(ValueError,match='incomplete studies'):
        release_limit(full[:1],14*MIB,2*MIB,3)
    with pytest.raises(ValueError,match='release quota'):
        release_limit(full,14*MIB,2*MIB+1,3)


def test_front_same_edge_changed_component():
    def scores(a):
        return front([dict(book=k,sh=float(i),annual=a if k=='B' else 1.,dd=-float(i),days=45.)
                      for i,k in enumerate(NAMES)])
    one=scores(1.)
    two=scores(1.+2**-52)
    docs=dict(author=dict(scores=one),independent=dict(scores=one))
    assert len(verify(docs))==288
    docs['independent']['scores']=two
    with pytest.raises(ValueError,match='coordinate order'):
        verify(docs)


def test_calendar_empty_and_banned():
    from s506.engine import COLUMNS,WITNESS
    from s506.schema import Snapshot
    from r05_adapter import PAPERS,TRADE,END
    from study06.paths import calendar
    dates=pd.bdate_range(TRADE,END)
    obs=pd.DataFrame([(p,str(d.date())) for d in dates for p in PAPERS],columns=['ticker','date'])
    empty=Snapshot(missing=511)
    for k in COLUMNS:
        obs[k]=getattr(empty,k)
    for k in WITNESS:
        obs[k]=False
    obs.loc[0,['ban','missing','current']]=[True,1023,2048]
    axis=pd.DataFrame([dict(ticker=PAPERS[0],vremya=address(dates[0].date(),12),
                         den=dates[0],zapret_div=True,div=0.)])
    frames,x=calendar(obs,axis)
    w=frames['windows']
    assert not x and w.ban.sum()==w.seen12.sum()==1 and w.free12.sum()==0
    assert frames['barriers'].n.sum()==31042 and not frames['funnel'].left.any()
    with pytest.raises(ValueError,match='ban at decision'):
        calendar(obs,axis.assign(zapret_div=False))
