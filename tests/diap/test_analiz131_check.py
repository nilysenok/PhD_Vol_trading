"""Small hand-built saved-view examples. No archives, generators or trading code."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from analiz131_check import analyse, evaluate
from analiz131_check_flow import calendar, cause
from analiz131_check_money import interval
from analiz131_check_schema import CTRL, P, LAYOUT, TYPES

D = pd.Timestamp('2018-12-31')
NEXT = pd.Timestamp('2019-01-03')
A = D+pd.Timedelta(hours=11)
B = D+pd.Timedelta(hours=17, minutes=50)
SYMBOLS = [f'T{j:02d}' for j in range(17)]


def frame(fields, rows):
    return pd.DataFrame(rows, columns=fields.split())


def example(p, cash):
    # A and B on one date. T02 is a common day entry. T03 is REF-only night after expiry.
    axes = [D-pd.Timedelta(days=3), D, NEXT]
    ticks = [axes[0], A-pd.Timedelta(minutes=10), A, A+pd.Timedelta(hours=1),
             B-pd.Timedelta(minutes=10), B+pd.Timedelta(minutes=30), NEXT+pd.Timedelta(minutes=10)]
    pos, daily, day, night, events, flags, decisions, orders, edges, ops, trades = ([] for _ in range(11))
    for j, i in enumerate(SYMBOLS):
        x = np.zeros(7)
        money, costs, buys, turns = (np.zeros(3) for _ in range(4))
        open_at = False
        has_day = not cash and j < 5 and p != 'REF118'
        has_night = not cash and j in (0,3) and p != 'DAY'
        if has_day:
            day.append((i,A,255,True,True,True,'ready'))
            ok = j != 1 if p in ('T','DAY') else (p == 'BASE' or j == 1 or j == 2)
            events.append((i,'a',A,1))
            flags.append((i,'a','DAY',ok,True,False,False,False,False))
            decisions.append((i,'a',ok,'selected' if ok else 'filter'))
            if ok:
                status = 'expired' if j == 3 else 'div' if j == 4 else 'filled'
                orders.append((i,'a',status))
                edges.append((i,'a',status,status,'filled' if status == 'filled' else 'none'))
                if status == 'filled':
                    x[2] = 1.
                    for idx, why in ((2,'entry'),(3,'cap')):
                        ops.append((i,'a',ticks[idx],.0005,101.,why,ticks[3]))
                    gross = [.11,-.03,.04][j]
                    money[1] = gross
                    costs[1], buys[1], turns[1] = .001,1,2
                    trades.append((len(trades),i,A,ticks[3],gross))
                open_at = True
        if has_night:
            night.append((i,D,'accepted'))
            events.append((i,'b',B,4))
            sold = bool(buys[1])
            flags.append((i,'b','NIGHT',True,not open_at,False,sold,open_at,False))
            reason = 'occupied_or_closed_day' if sold else ('spent' if open_at else 'selected')
            decisions.append((i,'b',not open_at,reason))
            if not open_at:
                mark = j == 3
                x[5] = 1.
                x[6] = float(mark)
                orders.append((i,'b','filled'))
                edges.append((i,'b','filled','filled','pending' if mark else 'filled'))
                ops.append((i,'b',ticks[5],.0005,100.,'entry',ticks[6]))
                if not mark:
                    ops.append((i,'b',ticks[6],.0005,100.,'cap',ticks[6]))
                money[1], money[2] = .025, -.01
                costs[1], buys[1], turns[1] = .0005,1,1
                if not mark:
                    costs[2], turns[2] = .0005,1
                trades.append((len(trades),i,ticks[5],pd.NaT if mark else ticks[6],.015))
        for bar, t in enumerate(ticks):
            pos.append((i,t.normalize(),t,bar,100.,x[bar]))
        for z, d in enumerate(axes):
            exp = [0.,x[1:6].mean(),max(x[5],x[6])][z]
            daily.append((i,d,money[z],exp,costs[z],buys[z],turns[z]))
    table = {
        'positions':frame('ticker den vremya bar close position', pos),
        'dni':frame('ticker den net eksp komissiya vhody oborot', daily),
        'rate':frame('date rate', [(d,.0365) for d in axes]),
        'day_hours':frame('ticker at m_mask ready discount anchor reason', day),
        'evening':frame('ticker day reason', night),
        'events':frame('ticker source_id signal_time bar', events),
        'decisions':frame('ticker source_id selected reason', decisions),
        'flags':frame('ticker source_id route g free occupied sold spent active', flags),
        'ledger':frame('ticker source_id timestamp fee price reason cap', ops),
        'orders':frame('ticker source_id status', orders),
        'edges':frame('ticker source_id own_status legacy_status exit_status', edges),
        'trades':frame('trade_id ticker vhod vyhod rezultat', trades),
    }
    ranking = table['trades'].sort_values(['rezultat','vhod','ticker'],ascending=[False,True,True]).copy()
    ranking['rank'] = np.arange(1,len(ranking)+1)
    ranking['removed'] = ranking['rank'] == 1
    table.update(best5_ranking=ranking, best5_selected=ranking.head(1))
    return table


def views(cash=False):
    screen = dict(sharpe=True,years=True,measure=True,drawdown=True,without_best5=True)
    stats = dict(sharpe_ew=1.5, prosadka_pct=-5., dohodnost_pct=3.,dolya_pribylnyh_dnej_pct=60.,
                 years={str(y):.01 for y in range(2015,2022)}, without_best5=1., mera=.1,
                 primary_screen=screen)
    out = {'C131:CTRL-S6':{v:dict(tables={},metadata={},metrics=deepcopy(stats)) for v in CTRL}}
    for p in P:
        out[f'C131:{p}-S6'] = dict(primary=dict(tables=example(p,cash), metadata={}, metrics=deepcopy(stats)))
    return out


def book(data, p='T'):
    return data[f'C131:{p}-S6']['primary']['tables']


@pytest.fixture(scope='module')
def result():
    return analyse(views())


def test_cash():
    out = analyse(views(True))
    tab = out['tables']
    assert out['status'] == 'INCONCLUSIVE'
    assert set(tab) == set(LAYOUT) and out['schema'] == 'C131.analysis.v1'
    for name in ['flow','pair','member','trade','match']:
        assert tab[name].empty
    assert tab['risk'].peak.isna().all() and tab['risk'].sync.eq(0.).all()
    assert tab['risk'].moved.eq(False).all()
    assert tab['cell']['mean'].isna().all() and len(tab['cell']) == 630
    assert len(tab['gate']) == 87
    assert tab['gate'].query('test == "mean"').reason.eq('under_support').all()
    assert tab['gate'].query('test == "k"').status.eq('FAIL').all()
    for name, table in tab.items():
        assert list(table) == ' '.join(LAYOUT[name]).split()
        assert all(table[k].dtype == pd.api.types.pandas_dtype(TYPES[k]) for k in table)


def test_timing_and_pairs(result):
    t = result['tables']
    assert result['status'] == 'INCONCLUSIVE'
    assert t['hours'].query('mask == -1').anchor.sum() == 5
    assert t['hours'].query('mask == 255').anchor.sum() == 5
    f = t['flow'].set_index(['p','i','at'])
    assert f.at[('T','T00',A),'held'] == 3600
    assert f.at[('REF118','T00',B),'wait_signal'] == 1800
    assert f.at[('REF118','T00',B),'wait_open'] == 0
    assert f.at[('T','T00',B),'prev_sell'] == A+pd.Timedelta(hours=1)
    n = t['night'].set_index(['p','i','d'])
    assert n.at[('T','T03',D),'cause'] == 'day_expired'
    assert n.at[('T','T00',D),'cause'] == 'day_closed'
    assert n.at[('RIGHT','T00',D),'result'] == 'BOTH'
    c = t['cell'].query("hour == 0 and regime == 'ALL'")
    assert len(c) == 18
    first = c.query("r == 'R1'").set_index(['p','side'])
    assert first.at[('BASE','U'),'n'] == 2 and first.at[('LEFT','U'),'n'] == 1
    assert first.at[('RIGHT','V'),'mean'] == -.03
    assert first.at[('DAY','D'),'total'] == .15
    assert t['joint'].query("p == 'BASE'").union_n.sum() == 3


def test_money_and_rank(result):
    t = result['tables']
    trades = t['trade'].set_index(['p','i'])
    ref = trades.loc['REF118','T00']
    assert ref.x1 == pytest.approx(.025-.2*.0365*3/365)
    assert ref.x2 == pytest.approx(-.01-.0365*3/365)
    assert trades.at[('REF118','T03'),'fee'] == .0005
    assert pd.isna(trades.at[('REF118','T03'),'exit'])
    assert trades.at[('T','T02'),'k'] == .04
    assert trades.at[('LEFT','T02'),'k'] == 0.
    m = t['match'].set_index(['p','i'])
    assert m.at[('LEFT','T02'),'dk_common'] == .04
    assert m.at[('LEFT','T00'),'kind'] == 'DAY_NIGHT'
    assert t['delta'].query("r == 'R2'").dk.eq(0.).all()
    assert t['daily'].query("p == 'REF118'").negatives.max() == 2
    assert t['risk'].sync.eq(0.).all()


@pytest.mark.parametrize('bad', ['id','coverage','masks','trade','fee','rank','exposure','order','bound','primary'])
def test_tamper(bad):
    v = views()
    t = book(v)
    if bad == 'id':
        del v['C131:CTRL-S6']
    elif bad == 'coverage':
        t['flags'] = t['flags'].iloc[1:]
    elif bad == 'masks':
        t['day_hours'].loc[0,'m_mask'] = 3
    elif bad == 'trade':
        t['trades'].loc[0,'rezultat'] += .1
    elif bad == 'fee':
        t['dni'].loc[1,'komissiya'] = 0.
    elif bad == 'rank':
        t['best5_selected'] = t['best5_selected'].head(0)
    elif bad == 'exposure':
        t['dni'].loc[1,'eksp'] = 1.
    elif bad == 'order':
        t['orders'].loc[0,'status'] = 'div'
    elif bad == 'bound':
        t['positions'].loc[0,'den'] = pd.Timestamp('2022-01-01')
    else:
        v['C131:T-S6']['primary']['metrics']['primary_screen']['years'] = False
    with pytest.raises(ValueError):
        analyse(v)


def test_decision_clock():
    due = SimpleNamespace(occupied=True,sold=False,at=B)
    assert cause(due,SimpleNamespace(own='filled',exit=B),None) == 'day_open'
    assert cause(due,None,SimpleNamespace(cap=B)) == 'held_due'
    assert cause(due,None,SimpleNamespace(cap=A)) == 'held_late'
    assert cause(due,None,SimpleNamespace(cap=B+pd.Timedelta(minutes=1))) == 'held'


def test_calendar_history():
    dates = pd.date_range('2014-12-11', periods=23)
    rows = [(i,d,d,100.+float(j > 0)) for i in SYMBOLS for j,d in enumerate(dates)]
    pos = frame('ticker den vremya close', rows)
    first, second = dates[-2:]
    assert calendar(pos)[1] == {first:'1', second:'0'}
    pos.loc[pos.den == second,'close'] = .01
    assert calendar(pos)[1][first] == '1'
    pos = pos[~((pos.den == dates[0]) & (pos.ticker >= 'T09'))]
    assert calendar(pos)[1][first] == '1'
    pos = pos[~((pos.den == dates[0]) & (pos.ticker == 'T08'))]
    assert calendar(pos)[1][first] == 'NA'


def test_first_dd_extrema():
    assert interval([-1,1,0,-1,0,1,-1]) == (1,3,-1.)


@pytest.mark.parametrize('dates,tickers',[(19,5),(20,4),(20,5)])
def test_support_thresholds(result, dates, tickers):
    out = deepcopy(result['tables'])
    c = out['cell']
    mask = (c.hour == 0) & (c.regime == 'ALL')
    c.loc[mask,['dates','tickers','mean']] = [dates,tickers,.01]
    v = views(True)
    scores = {'T':v['C131:T-S6']['primary']['metrics'], 'REF118':v['C131:REF118-S6']['primary']['metrics'],
              'CTRL':v['C131:CTRL-S6'][CTRL[-1]]['metrics']}
    expected = 'FAIL' if (dates,tickers) == (20,5) else 'INCONCLUSIVE'
    assert evaluate(scores,out) == expected
    assert out['gate'].query("test=='spread'").status.eq(expected).all()
    assert out['gate'].query("test=='mean'").status.eq('PASS' if expected=='FAIL' else expected).all()


def test_synchronous_dates_before_interval_filter():
    from analiz131_check_money import reduce_one
    dates = list(pd.date_range('2019-01-07', periods=5))
    money = [[0., -.10, .02, -.08, 0.],
             [0.,   0., -.01, .04, 0.],
             [0.,   0., -.02, .04, 0.],
             [0.,   0., -.01, .09, -.12]]
    data = example('T',True)
    daily, pos, trades, paths = [], [], [], {}
    for j, i in enumerate(SYMBOLS):
        for k,d in enumerate(dates):
            value = money[j][k] if j < 4 else 0.
            starts = int(k == 1 and j < 4)
            charge = int(k in (1,4) and j < 4)
            exposed = float(j < 4 and k >= 1)
            position = float(j < 4 and 1 <= k < 4)
            daily.append((i,d,value,exposed,.0005*charge,starts,charge))
            pos.append((i,d,position))
        if j < 4:
            paths[i,dates[1]] = SimpleNamespace(route='DAY',entry=dates[1],exit=dates[4])
            trades.append((j,i,dates[1],dates[4],sum(money[j])))
    data.update(positions=frame('ticker den position',pos),dni=frame('ticker den net eksp komissiya vhody oborot',daily),
                trades=frame('trade_id ticker vhod vyhod rezultat',trades),rate=frame('date rate',[(d,0.) for d in dates]))
    ranks = data['trades'].sort_values('rezultat',ascending=False).copy()
    ranks['rank'] = np.arange(1,5)
    ranks['removed'] = ranks['rank'] == 1
    data.update(best5_ranking=ranks, best5_selected=ranks.head(1))
    d, risk, _, _ = reduce_one('REF118',data,SYMBOLS,dates,paths,{})
    # Third negative lies outside its own DD. Positive T00 is still included.
    assert risk[0][5:8] == (.02,0.,.02)
    assert risk[3][7] == 0.
    assert sum(row[7] for row in risk) == pytest.approx(-.01)
    assert all(row[10] == 3 for row in d if row[2] == dates[2])


def test_order_independence_and_read_only():
    data = views()
    for p in P:
        tables = book(data,p)
        for key in ('events','edges','ledger','dni','trades','orders','decisions'):
            tables[key] = tables[key].iloc[::-1]
    copy = deepcopy(data)
    one, two = analyse(data), analyse(views())
    for name in LAYOUT:
        pd.testing.assert_frame_equal(one['tables'][name],two['tables'][name])
    for p in P:
        for k, table in book(copy,p).items():
            pd.testing.assert_frame_equal(table,book(data,p)[k])


def test_strict_bound_and_negative_tolerance(result):
    out = deepcopy(result['tables'])
    v = views(True)
    scores = {'T':v['C131:T-S6']['primary']['metrics'], 'REF118':v['C131:REF118-S6']['primary']['metrics'],
              'CTRL':v['C131:CTRL-S6'][CTRL[-1]]['metrics']}
    scores['T']['mera'] = .08
    out['risk'].loc[out['risk'].p.eq('T') & out['risk'].i.eq('T00'),'sync'] = -2e-12
    a = out['amount']
    a.loc[(a.p=='T') & (a.route=='ALL') & (a.state=='ALL') & (a.r=='R'),'x'] = 2.e-12
    evaluate(scores,out)
    g = out['gate'].set_index(['id','test'])
    assert g.at[('C131:PRIMARY:T-S6','mera'),'oriented_diff'] > 0
    assert g.at[('C131:FULL:T-S6','x'),'status'] == 'FAIL'
    assert g.at[('C131:FULL:T-S6~REF118-S6','sync'),'status'] == 'PASS'


def test_hours_and_mask_order():
    v = views(True)
    rows = [('T00', A,0,False,False,False,'missing'),
            ('T00', A+pd.Timedelta(hours=1),0,True,False,False,'ready'),
            ('T00', A+pd.Timedelta(hours=2),17,True,True,False,'ready'),
            ('T01', A,0,False,False,False,'zero'),
            ('T01', A-pd.Timedelta(days=1461),0,False,False,False,'cold')]
    for p in P:
        if p != 'REF118':
            book(v,p)['day_hours'] = frame('ticker at m_mask ready discount anchor reason',rows)
        if p != 'DAY':
            book(v,p)['evening'] = frame('ticker day reason',[('T00',D,'none'),('T01',D,'zero')])
    tables = analyse(v)['tables']
    losses = tables['loss'].set_index(['p','r','first'])
    assert losses.at[('BASE','R1','not_ready'),'n'] == 2
    assert losses.at[('LEFT','R1','hole'),'n'] == 1
    assert losses.at[('T','R1','no_discount'),'n'] == 1
    nights = tables['night'].set_index(['p','i','d'])
    assert nights.at[('T','T00',D),'slice'] == 'NO_SIGNAL'
    assert nights.at[('T','T01',D),'slice'] == 'NO_SLICE'
    assert nights.at[('T','T00',D),'result'] == 'NA'


def test_incomplete_own_tape():
    v = views()
    for p in ('T','BASE','DAY'):
        t = book(v,p)
        t['edges'].loc[t['edges'].ticker == 'T04',['own_status','legacy_status']] = ['pending','expired']
        t['orders'].loc[t['orders'].ticker == 'T04','status'] = 'pending'
    out = analyse(v)['tables']['flow'].set_index(['p','i','at'])
    row = out.loc['T','T04',A]
    assert row['own'] == 'pending' and row['legacy'] == 'expired'
    assert pd.isna(row['entry']) and pd.isna(row['gap'])
