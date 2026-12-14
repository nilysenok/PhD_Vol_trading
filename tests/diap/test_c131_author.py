"""Small author-only generated C131 checks. No loader, external assets or archives."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'
sys.path.insert(0, str(HERE))

from c107_book import prepare_market_boundary
from c110_source import prepare
from c131_author_hours import hours, passes
from c131_pipeline import ALL_IDS, SYMBOLS, SourceCache, callbacks, central_result

D = pd.Timestamp('2015-01-02')
STEP = pd.Timedelta(minutes=10)
A = sorted(SYMBOLS)[0]
PRIOR = pd.bdate_range(end=D-pd.Timedelta(days=1), periods=25)
TRACE = {'events','orders','decisions','ledger','crossings','evening','day_hours','flags','edges'}


def t(minute):
    return D+pd.Timedelta(minutes=minute)


def bars(mask=18, *, cash=False, omit=(), div=False, night=True):
    rows = []
    def add(at, close=100., v=100., ban=False):
        rows.append((at,100.,max(100.,close)+.25,min(100.,close)-.25,close,v,0.,ban))
    for day in PRIOR:
        for h in range(10,14):
            bit = {}
            for j in (1,2):
                if day == PRIOR[-j]:
                    bit = {10:(j-1)*3, 11:(j-1)*3+1, 12:(j-1)*3+2}
            for j in (3,4):
                if day == PRIOR[-j]:
                    bit = {11:j+3}
            for m in range(0,60,10):
                positive = m == 50 and h in bit and (mask & (1<<bit[h]))
                add(day+pd.Timedelta(hours=h,minutes=m),100.125 if positive else 100.)
    for m in (*range(600,800,10),1060,1100,1140,1440+600,4320+610):
        if m in omit:
            continue
        close = 100.
        v = 100.
        if not cash:
            if m in (650,710):
                close = 98.
            if m == 780 and night:
                close, v = 105., 500.
            if m == 660:
                v = 0.
        add(t(m),close,v,div and m==660)
    return pd.DataFrame(rows,columns='vremya open high low close volume div zapret_div'.split())


def market(raw=None):
    raw = bars() if raw is None else raw
    basket = {s:raw.copy() for s in sorted(SYMBOLS)}
    return pack(basket)


def pack(basket):
    value = prepare_market_boundary({'bary':basket})
    rates = pd.Series(.05, index=value['dni'])
    value.update(stavka=rates,c105_rate_view='generated',c105_rate_proof={'synthetic':True},
                 c105_rate_evidence={'rate_'+p+'_'+q:rates for p in ('adjusted','base')
                                   for q in ('nominal','calendar')})
    return value


def view(data, policy='T', **kwargs):
    return central_result(data, 'C131:'+policy+'-S6', **kwargs)['views']['primary']


def own(table):
    return table.loc[table.ticker==A].reset_index(drop=True)


@pytest.mark.parametrize('mask,policy', [(18,'T'), (18,'DAY'), (9,'LEFT'), (36,'RIGHT'), (192,'OLD'), (0,'BASE')])
def test_clock_bits(mask,policy):
    raw = bars(mask)
    frame,events = hours({A:prepare(raw,A)}, D,t(960))
    assert len(frame)==len(events)==1
    row=frame.iloc[0]
    assert (row['at'],row.m_mask,row.b_mask,row.anchor)==(t(660),255,mask,True)
    assert [row.d1,row.d2,row.d3,row.d4]==list(PRIOR[-4:][::-1])
    assert passes(policy,mask) and passes('BASE',mask)
    assert not passes(policy,0) or policy=='BASE'
    assert events.signal_time.iat[0]==t(660) and events.signal_start.iat[0]==t(650)


@pytest.mark.parametrize('kind',['hole','zero','shift'])
def test_left_missing_common_first_anchor(kind):
    raw=bars()
    index=raw.vremya.eq(PRIOR[-1]+pd.Timedelta(hours=10))
    if kind=='hole':
        raw=raw.loc[~index]
    elif kind=='zero':
        raw.loc[index,'volume']=0.
    else:
        raw.loc[index,'vremya']-=pd.Timedelta(minutes=5)
    frame,events=hours({A:prepare(raw,A)},D,t(960))
    assert list(frame.m_mask)==[254,255]
    assert list(frame.anchor)==[False,True]
    assert events.signal_time.iat[0]==t(720)


def test_policies_cash_and_metadata():
    data=market()
    cache=SourceCache()
    plans=callbacks(data,{}, {}, {'S5':{},'S6':{}})
    assert tuple(plans)==ALL_IDS
    for policy in ('REF118','BASE','LEFT','RIGHT','OLD','DAY','T'):
        result=view(data,policy,cache=cache)
        meta=result['metadata']
        assert meta['policy_years']==[2015] and meta['feature_version']=='C131:T-S6:1'
        tables=result['tables']
        assert TRACE.issubset(tables)
        assert tables['day_hours'].empty==(policy=='REF118')
        assert tables['evening'].empty==(policy=='DAY')
        orders=own(tables['orders'])
        assert list(orders.status)==['filled']
        ledger=own(tables['ledger'])
        assert ledger.reason.tolist()==['entry','cap']
        daytime=policy in ('T','DAY','BASE')
        assert ledger.timestamp.tolist()==([t(660),t(720)] if daytime else [t(1100),t(4320+610)])
        assert np.isclose(own(tables['dni']).komissiya.sum(),.001)
        assert own(tables['trades']).shape[0]==1
        if policy=='T':
            assert list(own(tables['decisions']).reason)==['selected','occupied_or_closed_day']
        if policy in ('LEFT','RIGHT','OLD'):
            assert list(own(tables['decisions']).reason)==['filter','selected']
    tables=view(market(bars(cash=True)))['tables']
    assert tables['ledger'].empty and tables['edges'].empty
    assert not tables['positions'].position.any()
    assert tables['flags'].free.dtype==bool and tables['orders'].bar.dtype=='int64'


@pytest.mark.parametrize('kind',['div','expiry','late','weekend'])
def test_spent_and_exit(kind):
    omit = {'div':(), 'expiry':(660,), 'late':(720,), 'weekend':tuple(range(720,1150,10))}[kind]
    raw=bars(omit=omit,div=kind=='div')
    tables=view(market(raw))['tables']
    order=own(tables['orders'])
    assert len(order)==1
    if kind in ('div','expiry'):
        assert order.status.iat[0]==('div' if kind=='div' else 'expired')
        assert not len(tables['ledger'])
        assert own(tables['decisions']).reason.tolist()==['selected','spent']
    else:
        ledger=own(tables['ledger'])
        assert ledger.timestamp.iloc[-1]==t(730 if kind=='late' else 2040)
        assert ledger.cap.iloc[-1]==t(720)


def test_individual_and_reference_horizons():
    data=market(bars(9))
    basket=dict(data['bary'])
    basket[A]=basket[A].loc[basket[A].vremya<=t(1060)]
    data=pack(basket)
    cache=SourceCache()
    for policy,expect in [('T','pending'),('REF118','expired')]:
        tables=view(data,policy,cache=cache)['tables']
        assert own(tables['orders']).status.iat[0]==expect
        edges=own(tables['edges']).iloc[0]
        assert (edges.own_status,edges.legacy_status,edges.exit_status)==('pending','expired','none')


@pytest.mark.parametrize('last,status',[(660,'mark'),(710,'pending')])
def test_no_synthetic_sale(last,status):
    raw=bars()
    tables=view(market(raw.loc[raw.vremya<=t(last)]))['tables']
    assert own(tables['edges']).exit_status.iat[0]==status
    assert own(tables['ledger']).fee.sum()==.0005
    assert pd.isna(own(tables['trades']).vyhod.iat[0])


@pytest.mark.parametrize('field,minute,phase,decisions,fills',[
    ('open',660,1,1,0), ('close',650,0,0,0), ('high',660,0,1,1),
    ('low',710,0,1,1), ('volume',720,0,1,2)])
def test_partial_boundary(field,minute,phase,decisions,fills):
    data=market()
    frame=data['bary'][A]
    frame.loc[frame.vremya==t(minute),field]=-1.
    with pytest.raises(ValueError) as err:
        view(data)
    failed=err.value
    assert failed.c131_partial_ticker==A
    assert failed.c131_damage[:3]==(t(minute) if phase else t(minute+10), phase, A)
    assert set(failed.c131_partial)==TRACE
    assert len(own(failed.c131_partial['decisions']))==decisions
    assert len(own(failed.c131_partial['ledger']))==fills


def test_cache_change_and_time_guard():
    data=market()
    cache=SourceCache()
    first=view(data,cache=cache)['tables']
    data['bary'][A].loc[lambda b:b.vremya==t(780),'volume']=0.
    with pytest.raises(ValueError,match='cache inputs changed'):
        view(data,cache=cache)
    second=view(data)['tables']
    pd.testing.assert_frame_equal(first['day_hours'],second['day_hours'])
    pd.testing.assert_frame_equal(own(first['ledger']),own(second['ledger']))
    for kwargs in ({'years':[2015,2015]},{'years':[2016]},{'offset':False},{'offset':1}):
        with pytest.raises(ValueError):
            view(data,**kwargs)
    data['bary'][A].loc[0,'i_setki']=1
    with pytest.raises(ValueError,match='raw grid mismatch'):
        view(data)


@pytest.mark.parametrize('which',['open','high'])
def test_first_damage_no_closed_bar(which):
    data=market()
    data['bary'][A].loc[0,which]=np.nan
    with pytest.raises(ValueError) as err:
        view(data)
    failed=err.value
    assert failed.c131_damage[-1]==0
    assert set(failed.c131_partial)==TRACE
    assert all(v.empty for v in failed.c131_partial.values())


def test_warmup_has_decisions_without_money():
    raw=bars()
    raw['vremya']-=pd.Timedelta(days=7)
    tables=view(market(raw))['tables']
    assert own(tables['decisions']).reason.tolist()==['warmup','warmup']
    assert tables['orders'].empty and not tables['positions'].position.any()


def test_shifted_open_gap_and_clock_cap():
    raw=bars(omit=(670,))
    raw.loc[raw.vremya==t(660),['vremya','open','high']]=[t(665),109.,110.]
    tables=view(market(raw))['tables']
    ledger=own(tables['ledger'])
    assert ledger.timestamp.tolist()==[t(665),t(720)]
    assert ledger.price.iat[0]==109.
    assert ledger.cap.tolist()==[t(720),t(720)]


def test_native_readiness_and_equal_discount():
    ctx=prepare(bars(),A)
    i=ctx['standard'].decision_time==t(660)
    ctx['standard'].loc[i,'Wstd']=100.
    ctx['standard'].loc[i,'A14']=1.
    ctx['standard'].loc[i,'close']=99.4
    first,events=hours({A:ctx},D,t(660))
    assert first.anchor.iat[0] and len(events)==1
    ctx['standard'].loc[i,'Vbar20']=0.
    second,events=hours({A:ctx},D,t(660))
    assert second.reason.iat[0]=='nonpositive' and not len(events)


def test_reference_direct_exact():
    from c118_pipeline import central_result
    data=market()
    before=central_result(data,'C118:S6-1')['views']['primary']['tables']
    after=view(data,'REF118')['tables']
    for key in ('orders','events','ledger','decisions','positions','dni','trades','best5_selected'):
        pd.testing.assert_frame_equal(before[key],after[key],check_dtype=False,check_exact=True)


def test_invalid_calendar_not_repaired_by_missing_indices():
    data=market()
    del data['setka']
    data['dni']=data['dni'][1:]
    with pytest.raises(ValueError,match='supplied calendar'):
        view(data)


def test_late_price_changes_neither_entry_nor_mask():
    data=market()
    original=view(data)['tables']
    changed=data['bary'][A]
    changed.loc[changed.vremya>=t(660),['open','high','low','close']]*=1.5
    later=view(data)['tables']
    pd.testing.assert_frame_equal(original['day_hours'],later['day_hours'])
    for key in ('events','decisions','orders','flags','edges'):
        pd.testing.assert_frame_equal(own(original[key]).iloc[:1],own(later[key]).iloc[:1])
    assert own(later['ledger']).price.iat[0]==150.


def test_empty_day_series_before_first_available_bar():
    raw=bars()
    raw=raw.loc[raw.vremya>=t(600)].copy()
    frame,events=hours({A:prepare(raw,A)},D-pd.Timedelta(days=1),t(960))
    no_data=frame.loc[frame['at']<D]
    assert len(no_data)==6 and no_data.reason.eq('missing').all()
    assert no_data.m_mask.eq(0).all() and no_data.bar.eq(-1).all()
    assert events.empty and frame.d1.isna().all()

