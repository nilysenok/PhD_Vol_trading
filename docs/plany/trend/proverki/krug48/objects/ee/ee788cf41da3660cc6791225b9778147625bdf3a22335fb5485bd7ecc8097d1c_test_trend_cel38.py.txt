"""Round38 independent synthetic contracts; no market/selection-period reads.
Implementation author does not own this file. Existing tests remain unchanged.
"""
import sys
import copy
import subprocess
import types
import hashlib
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
sys.path.insert(0, str(ROOT / 'scripts' / 'trend'))
sys.path.insert(0, str(ROOT / 'tests'))
import cel_dannye as D
import cel_grid37 as G37
import cel_grid38 as G38
import cel_sel37 as S37
import cel_sel38 as S38
import cel_sel25 as S25
import cel_sel12 as S12
import cel_run13 as R13
from test_trend_cel import caught
from test_trend_cel34 import market17
from test_trend_cel37 import wp_market
import cel_cmd38 as C38
import cel_run38 as R38
import cel_run9 as R9
import cel_doc38 as DOC38

WINDOWS, LEVELS = (126, 252, 504), (45, 50, 55, 60)


def canonical(w, p, suffix='+dv'):
    token = 'wpa252' if (w, p) == (252, 50) else f'wpa{w}p{p}'
    return G38.CONTROL.replace('wpa252', token)[:-3] + suffix


def test_grid_has_11_new_dv_11_raw_and_control_is_original_object():
    pts = G38.krug38()
    expected = [canonical(w, p) for w in WINDOWS for p in LEVELS if (w, p) != (252, 50)]
    assert [p.name for p in pts] == expected + [n[:-3] for n in expected]
    assert len(set(p.name for p in pts)) == 22
    assert not set(p.name for p in pts) & set(G37.all_by_name37())
    assert G38.CONTROL not in expected and G38.make38(252, 50) == G37.all_by_name37()[G38.CONTROL]
    assert {f: sum(p.fam == f for p in pts) for f in ('G8A', 'G8B', 'G8C')} == {'G8A': 4, 'G8B': 3, 'G8C': 4}
    assert all(p.dv == 'dv' and p.wp == 1 and p.eq == p.xu == 0 for p in pts[:11])
    assert all(p.dv == '' and p.fam.endswith('0') for p in pts[11:])
    assert all(p.bs == G38.S4W and p.base == p.name[:-3] and p.src == p.base for p in pts[:11])


@pytest.mark.parametrize('w', WINDOWS)
@pytest.mark.parametrize('p', LEVELS)
def test_names_roundtrip_all_suffixes_and_effective_params(w, p):
    pt = G38.make38(w, p)
    assert pt.name == canonical(w, p) and S38.params(pt) == (w, p)
    allp = G38.all_by_name38()
    for suffix in ('+dv', '', '+exd'):
        n = canonical(w, p, suffix)
        assert G38.parse_name(n) == (w, p, suffix)
        assert n in allp and S38.params(allp[n]) == (w, p)


@pytest.mark.parametrize('bad', ['wpa125p50', 'wpa252p50', 'wpa504p65', 'wpa0126p50',
                                 'wpa126p050', 'wpa126p45extra', 'wpa126p45+wpa252',
                                 'wpa126p45+dv+dv', 'wpa252extra', 'wpa126', 'wpa252p5'])
def test_parser_rejects_noncanonical_unknown_partial_and_duplicate_tokens(bad):
    n = G38.CONTROL.replace('wpa252', bad)
    with pytest.raises(ValueError):
        G38.parse_name(n)


def test_parser_rejects_replaced_suffix():
    with pytest.raises(ValueError):
        G38.parse_name(canonical(126, 45)[:-3]+'XYZ')


@pytest.mark.parametrize('w,p', [(125, 50), (126, 65), ('126', 50), (126., 50), (True, 50), (126, False)])
def test_constructor_rejects_invalid_parameters(w, p):
    with pytest.raises(ValueError):
        G38.make38(w, p)


def test_neighbour_graph_contains_legacy_control_and_only_adjacent_thresholds():
    for w in WINDOWS:
        assert G38.family_nodes(('G8A', 'G8B', 'G8C')[WINDOWS.index(w)]) == [canonical(w, p) for p in LEVELS]
        for p in LEVELS:
            for suffix in ('+dv', '', '+exd'):
                assert G38.neighbours_names(canonical(w, p, suffix)) == [canonical(w, q, suffix) for q in LEVELS if abs(q-p) == 5]
    assert G38.neighbours_names(canonical(252, 45)) == [G38.CONTROL]
    assert G38.CONTROL in G38.neighbours_names(canonical(252, 55))


def hand_series():
    rng = np.random.default_rng(38)
    days = np.datetime64('2015-01-01') + 2*np.arange(900)
    return {t: (days, rng.random(900) > .3, rng.random(900) > (.35+.02*j)) for j, t in enumerate(D.TICKERS)}


def oracle(series, f, w, minimum=20):
    result = np.full(17, np.nan)
    for j, t in enumerate(D.TICKERS):
        if t not in series:
            continue
        days, live, up = series[t]
        ix = [i for i in range(len(days)) if days[i] < f][-w:]
        eligible = [i for i in ix if live[i]]
        if len(eligible) >= minimum:
            result[j] = sum(bool(up[i]) for i in eligible) / len(eligible)
    return result


def check_values():
    s = hand_series()
    for w in WINDOWS:
        for p in LEVELS:
            pt = G38.make38(w, p)
            for index in (19, 20, 125, 252, 699, 700):
                f = s[D.TICKERS[0]][0][index]
                assert np.allclose(S38.wp_values(s, f, pt), oracle(s, f, w), atol=0, rtol=0, equal_nan=True)


def test_all_windows_use_only_last_w_completed_sessions():
    check_values()


def test_current_day_long_sessions_and_both_off_by_one_mutants_are_caught(monkeypatch):
    real = S38.wp_values
    for shift in (-1, 1):
        with monkeypatch.context() as m:
            m.setattr(S38, 'wp_values', lambda s, f, pt, shift=shift: oracle(s, f, S38.params(pt)[0]+shift))
            assert caught(check_values), f'window{shift:+d}'
    with monkeypatch.context() as m:
        m.setattr(S38, 'wp_values', lambda s, f, pt: real(s, f+np.timedelta64(1, 'D'), pt))
        assert caught(check_values), 'current session'
    with monkeypatch.context() as m:
        def last_long(s, f, pt):
            out = np.full(17, np.nan)
            for j, t in enumerate(D.TICKERS):
                d, live, up = s[t]
                ix = np.flatnonzero((d < f) & live)[-S38.params(pt)[0]:]
                if len(ix) >= 20:
                    out[j] = up[ix].mean()
            return out
        m.setattr(S38, 'wp_values', last_long)
        assert caught(check_values), 'W eligible instead of W all sessions'


def check_minimum():
    days = np.datetime64('2016-01-01') + np.arange(30)
    s = {D.TICKERS[0]: (days, np.arange(30) < 19, np.ones(30, bool)),
         D.TICKERS[1]: (days, np.arange(30) < 20, np.arange(30) < 10)}
    for w in WINDOWS:
        v = S38.wp_values(s, days[-1], G38.make38(w, 50))
        assert np.isnan(v[0]) and v[1] == .5 and np.isnan(v[2:]).all()


def test_minimum_19_20_and_min19_mutant(monkeypatch):
    check_minimum()
    monkeypatch.setattr(S38, 'wp_values', lambda s, f, pt: oracle(s, f, S38.params(pt)[0], minimum=19))
    assert caught(check_minimum)


def check_thresholds():
    for w in WINDOWS:
        for p in LEVELS:
            pt = G38.make38(w, p)
            level = p/100
            v = np.array([level-1e-10, level, level+1e-10, np.nan, 0., 1.])
            assert S38.wp_ok(v, pt).tolist() == [False, True, True, False, False, True]


def test_all_thresholds_inclusive_nan_rejected_and_mutants_caught(monkeypatch):
    check_thresholds()
    for mutant in (lambda v, pt: np.isfinite(v) & (v > S38.params(pt)[1]/100),
                   lambda v, pt: np.isfinite(v) & (v >= .5)):
        with monkeypatch.context() as m:
            m.setattr(S38, 'wp_ok', mutant)
            assert caught(check_thresholds)


def test_first_bar_and_dividend_return_zero_are_same_convention_as37():
    days = np.datetime64('2018-01-01')+np.arange(3)
    b = SimpleNamespace(day=np.repeat(days, 2))
    assert S37.first_bar_state(b, np.array([0, 1, 1, 0, 0, 1]), days).tolist() == [False, True, False]
    db = SimpleNamespace(c=np.array([100., 90., 90.]), div=np.array([0., 10., 1.]), rc=None)
    r = S37.day_returns(db)
    assert np.isnan(r[0]) and r[1] == 0 and r[2] > 0
    db.div = None
    raw = S37.day_returns(db)
    assert raw[1] < 0 and raw[2] == 0


def test_legacy_helpers_and_control_exact_with_no_global_parameter_mutation():
    s = hand_series(); f = s[D.TICKERS[0]][0][700]
    expected = S37.wp_values(s, f).copy()
    for pt in G38.dv_points()[::-1]:
        S38.wp_values(s, f, pt); S38.wp_ok(expected, pt)
    assert np.array_equal(S37.wp_values(s, f), expected, equal_nan=True)
    assert np.array_equal(S38.wp_values(s, f, G38.make38(252, 50)), expected, equal_nan=True)
    assert (S37.WP_WIN, S37.WP_LEVEL, S37.WP_MIN) == (252, .5, 20)


def test_synthetic_old_nodes_unchanged_control_exact_and_cross_market_caches(monkeypatch):
    mk = wp_market(n=560)
    old_names = [G37.S4X, G38.CONTROL, G37.family_nodes('G7B')[1]]
    old_pts = [G37.all_by_name37()[n] for n in old_names]
    # Freeze the actual pre38 implementation, rather than compare two calls of new code.
    blob = 'b5e1ad7c23f6d7ca615af5bb1ea3dc45d7f6435d'  # Exact recovered round37 snapshot.
    source = subprocess.check_output(['git', 'show', '17d819d68:scripts/trend/cel_sel25.py'], cwd=ROOT)
    git_hash = lambda b: hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
    if git_hash(source) != blob:
        source = subprocess.check_output(['git', 'show', blob], cwd=ROOT)
    assert git_hash(source) == blob
    legacy = types.ModuleType('legacy_sel25_before38')
    legacy.__file__ = str(ROOT/'scripts/trend/cel_sel25.py')
    exec(compile(source, legacy.__file__, 'exec'), legacy.__dict__)
    with monkeypatch.context() as m:
        m.setattr(R13, 'S25', legacy)
        before = [R13.wides_on(mk, p, {}) for p in old_pts]
    shared = {}
    for pt in G38.dv_points():
        wc, wn = R13.wides_on(mk, pt, shared)
        assert max(abs(w.P).sum(axis=1).max()/17 for w in (wc, wn)) <= 1+1e-9
    for p, pair in zip(old_pts, before):
        got = R13.wides_on(mk, p, shared)
        for a, b in zip(pair, got):
            assert a.scale == b.scale
            assert all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ('P', 'G', 'C', 'E', 'M'))
    old_control = G37.all_by_name37()[G38.CONTROL]
    probe = G38.P38(**{f.name: getattr(old_control, f.name) for f in fields(G37.P37)})
    for expected, actual in zip(before[1], R13.wides_on(mk, probe, {})):
        assert expected.scale == actual.scale
        assert all(np.array_equal(getattr(expected, k), getattr(actual, k)) for k in ('P', 'G', 'C', 'E', 'M'))
    # Distinct supplied signal series must never share parameter-only cached values.
    s = hand_series(); f = s[D.TICKERS[0]][0][700]
    inverted = {t: (d, live, ~up) for t, (d, live, up) in s.items()}
    for pt in [*G38.dv_points(), *G38.dv_points()[::-1]]:
        for source in (s, inverted, s):
            assert np.array_equal(S38.wp_values(source, f, pt), oracle(source, f, S38.params(pt)[0]), equal_nan=True)


def test_wpa_never_replaces_excluded_ranked_stock(monkeypatch):
    mk = wp_market(n=560)
    pt = G38.make38(126, 50)
    base = G37.all_by_name37()[G38.S4X]
    a = S25.review25(mk, base, {})
    monkeypatch.setattr(S38, 'wp_values', lambda s, f, p: np.full(17, np.nan))
    b = S25.review25(mk, pt, {})
    assert np.array_equal(a[2], b[2]) and not b[3].any()
    assert not S25.held_grid25(mk, pt, {})[3].any()


def test_replacement_mutation_is_caught(monkeypatch):
    def check():
        sig = np.ones((1, 17), bool); sig[0, 0] = False
        got = S12._alloc(sig, np.zeros(1, np.int64), np.arange(17, dtype=np.int64)[None, :], 3, 3, False)
        assert np.flatnonzero(got[0]).tolist() == [1, 2]
    check(); real = S12._alloc
    monkeypatch.setattr(S12, '_alloc', lambda s, mi, o, pl, pool, sticky: real(s, mi, o, pl, 17, sticky))
    assert caught(check)


def test_mixed_series_cache_mutant_is_caught(monkeypatch):
    real = S38.wp_values
    def check():
        s = hand_series(); f = s[D.TICKERS[0]][0][700]; p = G38.make38(126, 50)
        other = {t: (d, l, ~u) for t, (d, l, u) in s.items()}
        for source in (s, other, s):
            assert np.array_equal(S38.wp_values(source, f, p), oracle(source, f, 126), equal_nan=True)
    check(); cache = {}
    def bad(s, f, p):
        key = S38.params(p)
        if key not in cache:
            cache[key] = real(s, f, p)
        return cache[key]
    monkeypatch.setattr(S38, 'wp_values', bad)
    assert caught(check)


def test_review_cache_keeps_raw_and_dividend_markets_separate_in_both_orders():
    raw = wp_market(n=560); dv = copy.deepcopy(raw)
    for db in dv.bars['D'].values():
        # Same prices and states, but every negative day becomes positive after credit.
        db.div = np.r_[0., np.abs(np.diff(db.c))+1.]
    points = [G38.make38(w, p) for w, p in ((126, 45), (252, 55), (504, 60))]
    shared = {}; changed = False
    for pt in points + points[::-1]:
        answers = []
        for mk in (raw, dv, raw):
            expected = S25.review25(mk, pt, {})
            actual = S25.review25(mk, pt, shared)
            assert all(np.array_equal(a, b) for a, b in zip(expected, actual))
            answers.append(actual[3])
        changed |= bool((answers[0] != answers[1]).any())
        assert np.array_equal(answers[0], answers[2])
    assert changed, 'fixture must distinguish raw versus dividend eligibility'


def synthetic_registry():
    def row(pt, num, krug):
        r = dict.fromkeys(R9.COLS9, 0.)
        r.update(num=num, name=pt.name, fam=pt.fam, krug=krug, strat=pt.strat, base=pt.base, wts=pt.wts,
                 sharpe=1.2, sharpe_h1=1.1, sharpe_h2=1.3, sharpe_next=1.19, ret_k=20., wr_t=52.5,
                 ret=20., wr=53., dd=-15., tpy=2., tpy_k=2.,
                 dd_port=-15., mera=0., mera_t=0., mera_k=0., K_k=0., admitted=True)
        return r
    old = pd.DataFrame([row(G37.all_by_name37()[canonical(252, 50, suffix)], i+1, 37)
                        for i, suffix in enumerate(('+dv', ''))])
    old['K_k'] = .87654321
    wpr = G37.family_nodes('G7B')[1]
    old = pd.concat([old, pd.DataFrame([row(G37.all_by_name37()[n], i+3, 37)
                                       for i, n in enumerate((wpr, wpr[:-3]))])], ignore_index=True)
    new = pd.DataFrame([row(pt, len(old)+i+1, 38) for i, pt in enumerate(G38.krug38())])
    return old, R38.add_k38(new, old)


def test_append_only_22_rows_repeat_and_stale_snapshot_do_not_change_file(tmp_path, monkeypatch):
    monkeypatch.setattr(R9.KAL, 'dev_factor', lambda: 1.)
    old, new = synthetic_registry(); path = tmp_path/'reestr.csv'
    old[R9.COLS9].to_csv(path, index=False); snapshot = path.read_bytes()
    C38.append38(new, path, snapshot)
    after = path.read_bytes()
    assert after.startswith(snapshot) and len(pd.read_csv(path)) == len(old)+22
    assert list(pd.read_csv(path).name[-22:]) == [p.name for p in G38.krug38()]
    for snap in (snapshot, after):
        with pytest.raises(ValueError):
            C38.append38(new, path, snap)
        assert path.read_bytes() == after
    assert np.array_equal(old.K_k.values[:2], np.full(2, .87654321))


def test_append_validates_entire_batch_before_any_write_and_control_is_not_a_new_attempt(tmp_path, monkeypatch):
    monkeypatch.setattr(R9.KAL, 'dev_factor', lambda: 1.)
    old, new = synthetic_registry(); path = tmp_path/'reestr.csv'
    old[R9.COLS9].to_csv(path, index=False); snapshot = path.read_bytes()
    mutants = [new.iloc[:-1].copy(), pd.concat([new, old.iloc[:1]], ignore_index=True)]
    for col, value in [('name', G38.CONTROL), ('num', 1000), ('fam', 'G7B'), ('ret_k', np.nan), ('K', 123.)]:
        d = new.copy(); d.loc[d.index[-1], col] = value; mutants.append(d)
    for bad in mutants:
        with pytest.raises(ValueError):
            C38.append38(bad, path, snapshot)
        assert path.read_bytes() == snapshot


def check_graph_k():
    old, new = synthetic_registry()
    old = old.copy(); new = new.copy()
    old['mera'] = old['mera_t'] = .8
    for i, p in enumerate(G38.krug38()):
        new.loc[new.name == p.name, 'mera'] = (i+1)/100
        new.loc[new.name == p.name, 'mera_t'] = (i+1)/50
    got = R38.add_k38(new, old).set_index('name')
    measures = dict(zip(pd.concat([old, new]).name, pd.concat([old, new]).mera))
    for pt in G38.krug38():
        w, p, suffix = G38.parse_name(pt.name)
        nbs = [canonical(w, q, suffix) for q in LEVELS if abs(q-p) == 5]
        want = sum(measures[n] for n in [pt.name, *nbs])/(len(nbs)+1)
        assert got.loc[pt.name, 'K'] == pytest.approx(want, abs=1e-14)
    assert got.loc[canonical(252, 45), 'K'] == pytest.approx((measures[canonical(252, 45)]+.8)/2)


def test_k_includes_self_and_legacy_control_and_graph_mutant_is_caught(monkeypatch):
    check_graph_k(); real = G38.neighbours_names
    monkeypatch.setattr(G38, 'neighbours_names', lambda n: [x for x in real(n) if x not in (G38.CONTROL, G38.CONTROL[:-3])])
    assert caught(check_graph_k)


def candidate_rows(control_wins=False):
    specs = [(canonical(126, 45), 'G8A', .01, 1.4, .8, 53., 20.),
             (canonical(126, 50), 'G8A', .03, 1.1, 1., 52., 20.),
             (canonical(126, 55), 'G8A', .032, 1.2, 1.1, 52., 20.),
             (canonical(126, 60), 'G8A', 0., 1.5, 1.2, 51.8, 20.),
             (G38.CONTROL, 'G8B', .01 if control_wins else .1, 1.1, 1., 52.4, 20.),
             (canonical(252, 45), 'G8B', .03, 1.2, 1.1, 52.4, 20.),
             (canonical(504, 45), 'G8C', 0., 1.4, 1.1, 52.4, 14.)]
    return pd.DataFrame([dict(name=n, fam=f, strat='S4', kk=k, K_k=k, cx=8, sharpe=sh, sh1=h1, sh2=1.3,
                              ret_k=ret, wr_t=wr, wr_base=51.69, wr_x=51.88, num=i+1, admitted=True,
                              nsh=-sh, wr_no30=100.) for i, (n, f, k, sh, h1, wr, ret) in enumerate(specs)])


def check_select(monkeypatch, control_wins=False):
    monkeypatch.setattr(DOC38, 'node_rows', lambda df: candidate_rows(control_wins))
    empty = pd.DataFrame({'krug': [], 'name': []})
    named, dropped, over, none = DOC38.select38(empty, [])
    assert named['S4 из G8A'] == canonical(126, 55)  # .2pp K tie => higher Sharpe, after conditions.
    assert 'S4 из G8C' in none  # High diagnostic wr_no30 must not replace wr_t or income.
    if control_wins:
        assert 'S4 из G8B' in none and 'S4 из G8B' not in named
    else:
        assert named['S4 из G8B'] == canonical(252, 45)


def test_candidate_conditions_precede_k_u6_and_control_win_has_no_replacement(monkeypatch):
    check_select(monkeypatch); check_select(monkeypatch, True)
    for attr in ('share_ok', 'reach_targets', 'halves_ok'):
        with monkeypatch.context() as m:
            m.setattr(DOC38, attr, lambda rows: rows)
            assert caught(check_select, m), attr


def test_calendar_k_uses_known_graph_and_preserves_old_control_k37():
    old, new = synthetic_registry()
    old['mera_k'] = .8
    new['mera_k'] = np.arange(1, len(new)+1)/100
    refs = pd.concat([old.iloc[:1].assign(name=n) for n in (G38.S4W, G38.S4X)], ignore_index=True)
    full = pd.concat([old, new, refs], ignore_index=True)
    rows = DOC38.node_rows(full).set_index('name')
    measures = dict(zip(full.name, full.mera_k))
    for w in WINDOWS:
        for p in LEVELS:
            name = canonical(w, p)
            hood = [name]+[canonical(w, q) for q in LEVELS if abs(p-q) == 5]
            assert rows.loc[name, 'K_k'] == pytest.approx(sum(measures[n] for n in hood)/len(hood))
    assert full.loc[full.name == G38.CONTROL, 'K_k'].iloc[0] == .87654321


@pytest.mark.parametrize('w,p,suffix', [(126, 45, '+dv'), (252, 60, '+dv'), (504, 55, '+exd')])
def test_synthetic_opening_new_nodes_and_exd_only_on_temporary_paths(tmp_path, monkeypatch, w, p, suffix):
    import cel_vorota as V
    from test_trend_cel12 import open_kw
    s3 = G38.S3H if suffix == '+dv' else G38.S3H[:-3]+'+exd'
    s4 = canonical(w, p, suffix)
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [('vorota', True)] and row['num'] == 1
    assert (tmp_path/'vorota'/'1'/(s4+'.parquet')).exists()


def test_grid_control_count_mutant_is_caught(monkeypatch):
    real = G38.krug38
    monkeypatch.setattr(G38, 'krug38', lambda: real()+[G38.make38(252, 50)])
    assert caught(test_grid_has_11_new_dv_11_raw_and_control_is_original_object)


def test_check_svod_itog_on_copy_with_synthetic_38_and_exd(tmp_path_factory, monkeypatch, capsys):
    # Executed after integration only: helpers isolate all writes in a copy.
    import cel as CEL
    import cel_run as R
    import cel_vorota as V
    import cel_svod as SV
    import cel_itog3 as IT3
    import cel_itog as IT
    import cel_itog2 as IT2
    from test_trend_cel14 import copy_dir
    from test_trend_cel12 import open_kw
    from trend_gate_fixture3839 import integration_gate_market as gate_market17,actual_performance_rate
    tmp = tmp_path_factory.mktemp('cel38integration')
    copy_dir(R.CEL, tmp)
    opened = {(r['s3'], r['s4']) for r in V.read_rows(tmp/'vorota.csv')}
    free = next(n for n in [p.name for p in G38.dv_points()]
                if (G38.S3H, n) not in opened and (G38.S3H[:-3]+'+exd', n[:-3]+'+exd') not in opened)
    rate=actual_performance_rate(); mp = pytest.MonkeyPatch(); rows = []
    try:
        for s3, s4 in [(G38.S3H, free), (G38.S3H[:-3]+'+exd', free[:-3]+'+exd')]:
            _, kw = open_kw(tmp, mp, s3, s4,kr=rate)
            kw.update(propusk=tmp/'propuska.csv', vorota=tmp/'vorota.csv', outroot=tmp/'vorota', loader3=gate_market17)
            rows.append(V.open_pair(s3, s4, **kw))
    finally:
        mp.undo()
    monkeypatch.setattr(V, 'VOROTA', tmp/'vorota.csv')
    monkeypatch.setattr(R, 'CEL', tmp)
    assert SV.cmd_svod(path=tmp/'svod38.md')['open'] == rows[-1]['num']
    report = IT3.cmd_itog3(rows[0]['num'], path=tmp/'itog38.md', journal=tmp/'ustoj.csv', now='2026-12-10 12:00:00')
    assert report['twin'] == rows[-1]['num']
    assert IT.check_itog() == [] and IT2.check_itog2() == []
    CEL.cmd_check()
    assert capsys.readouterr().out.strip().endswith('OK')


def test_longest_canonical_legend_names_preserved_without_widening_fenced_tables(monkeypatch):
    import cel_doc38b as B38
    import cel_doc21b as OLD
    names = [n for f in G38.FAMILY_RU38 for n in G38.family_nodes(f)]
    longest = canonical(504, 45)
    assert longest in names and len(longest)+1 > 60 and len(names) == 12
    ids = B38.make_ids()
    def check():
        text = B38.legend(ids, names)+'\n'+B38.block(['id', 'wr'], [['G8C01', '52.4']])
        fenced = False
        for line in text.splitlines():
            if line.startswith('```'):
                fenced = not fenced
            elif fenced:
                assert len(line) <= 60
        assert all(f'`{n}`' in text for n in names)
        assert not fenced
    check()
    with monkeypatch.context() as m:
        m.setattr(B38, 'legend', OLD.legend)
        with pytest.raises(ValueError, match='имя длиннее блока'):
            check()
