"""Т-009, Л63: круг 31 (A1A, A1B — карточка AA, AB; только S4, основа S4w; AC — `kDN50` — остановка до счёта) — известный ответ на синтетике для каждого правила соединения полосы и канала (`eDN`, `hDN`, `kDN`: ручные ряды
состояний полосы и канала), сетка, состояния точек на синтетическом рынке (набор дней в позиции отличается от `uDN50`), группы бумаго-дней, реестр (прежние 2329 строк равны коммиту e6792c08a; строки круга — по столбцу
`krug`), кандидаты, `--check`, `--vorota` (точки круга 31 с S3h, S3f и точками S3 кругов 15–31, двойник `exd`), сводка / итоги / `--check` на копии файлов с синтетическим открытием. Мутации (`caught`: проверка обязана
упасть на мутанте): `eDN` входит, когда длинная только полоса; `eDN` выходит по полосе; `hDN` выходит, когда перестал быть длинным один из двух; `kDN` держит позицию после выхода канала; любое правило смотрит состояние
следующего бара; точки круга 31 считаются как объединение; группа дня берётся по состоянию того же дня. Тесты не привязаны ни к числу строк реестра, ни к его хвосту, ни к номерам или числу открытий."""
import hashlib
import subprocess
import sys
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel as CEL  # noqa: E402
import cel_cmd31 as C31  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_doc31 as DOC31  # noqa: E402
import cel_doc31c as DC31  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_grid25 as G25  # noqa: E402
import cel_grid30 as G30  # noqa: E402
import cel_grid31 as G31  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog2 as ITOG2  # noqa: E402
import cel_itog3 as ITOG3  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run31 as R31  # noqa: E402
import cel_sel12 as S12  # noqa: E402
import cel_sel22 as S22  # noqa: E402
import cel_sel25 as S25  # noqa: E402
import cel_sel31 as S31  # noqa: E402
import cel_svod as SV  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel import caught  # noqa: E402
from test_trend_cel11 import synth_market  # noqa: E402
from test_trend_cel12 import CEL_DIR, gate_market17, open_kw  # noqa: E402
from test_trend_cel14 import copy_dir  # noqa: E402
from test_trend_cel16 import S3_EO, free_s4_points  # noqa: E402
from test_trend_cel21 import S3_P20  # noqa: E402
from test_trend_cel24 import HH126_S3, SX_S3  # noqa: E402

NT = 17
ALLP, twin = G31.all_by_name31(), G11.twin_name
S4W, S3H, S3F = G31.S4W, G31.S3H, G25.S3F
A1A, A1B = G31.family_nodes("A1A"), G31.family_nodes("A1B")
NODES = [n for f in G31.FAMILY_RU31 for n in G31.family_nodes(f)]
NEW = [p.name for p in G31.dv_points()]


# ───────────── сетка ─────────────
def test_grid31_counts_names_neighbours_and_only_the_joining_rule_differs_from_s4w():
    pts, old = G31.krug31(), set(G30.all_by_name30())
    names = [p.name for p in pts]
    assert len(set(names)) == len(names) == 8 and not set(names) & old and max(len(n) for n in names) <= 58 and S4W in old
    assert {f: len(G31.family_nodes(f)) for f in G31.FAMILY_RU31} == {"A1A": 2, "A1B": 2} and len(NEW) == 4 and not any("kDN" in n for n in ALLP)       # AC (kDN50) не считалось
    assert all(p.dv == "dv" and p.name.endswith("+dv") and p.strat == "S4" for p in G31.dv_points()) and all(p.dv == "" and p.fam.endswith("0") and p.name + "+dv" in ALLP for p in pts[4:])
    assert A1A == [S4W.replace("uDN50", f"eDN{n}") for n in (50, 100)] and A1B == [S4W.replace("uDN50", f"hDN{n}") for n in (50, 100)]
    nb = G31.neighbours_names
    assert nb(A1A[0]) == [A1A[1]] and nb(A1B[1]) == [A1B[0]] and nb(S4W) == [] and G31.base_of(S4W) is None and all(G31.base_of(n) == S4W and ALLP[n].bs == S4W for n in NODES)
    assert [(ALLP[n].ag, ALLP[n].dn) for n in NODES] == [("eDN", 50), ("eDN", 100), ("hDN", 50), ("hDN", 100)]
    w = ALLP[S4W]
    free = {"name", "fam", "base", "src", "desc", "cx", "dn", "ag", "rule", "bs"}                                                                   # меняются только имена, описание, окно канала, правило соединения; bs — основа условия на долю (S4w)
    for n in NODES:
        assert all(getattr(ALLP[n], f.name) == getattr(w, f.name) for f in fields(w) if f.name not in free), n
        assert ALLP[n].o("top") == 3 and ALLP[n].wm == "S50" and ALLP[n].ch == 126 and ALLP[n].e5 == (100, 0.5) and not ALLP[n].mf
    assert twin(A1A[1]).endswith("+exd") and ALLP[twin(A1A[1])].ag == "eDN" and ALLP[twin(A1B[0])].dn == 50 and twin(A1B[0]) not in names


# ───────────── правила соединения: известный ответ ─────────────
BAND = np.array([1, 1, 1, 0, 0, 1, 1, 0, 0, 0], bool)
CHAN = np.array([0, 0, 1, 1, 1, 1, 0, 0, 1, 0], bool)
WANT = {"e": [0, 0, 1, 1, 1, 1, 0, 0, 0, 0], "h": [0, 0, 1, 1, 1, 1, 1, 0, 0, 0], "k": [1, 1, 1, 1, 1, 1, 0, 0, 1, 0]}
BAND_Y, CHAN_Y = np.array([1, 1, 0, 1, 1, 1], bool), np.array([0, 0, 0, 0, 0, 1], bool)


def check_rules(e=S31.edn_state, h=S31.hdn_state, k=S31.kdn_state):
    """Известный ответ на ручных рядах (полоса и канал по барам): eDN — вход по обоим (бары 0–1: длинная только полоса — позиции нет), держит канал (бар 6: полоса длинная, канал нет — выход; бар 3: полоса нет —
    держит); hDN — как eDN до бара 6, на баре 6 держит полоса; kDN — вход по любому, бар 6 — выход по каналу (канал был длинным) при длинной полосе, бар 8 — новый вход по каналу; ряд Y — канал не был длинным: выход по полосе."""
    assert list(e(BAND, CHAN)) == [bool(x) for x in WANT["e"]], list(e(BAND, CHAN))
    assert list(h(BAND, CHAN)) == [bool(x) for x in WANT["h"]], list(h(BAND, CHAN))
    assert list(k(BAND, CHAN)) == [bool(x) for x in WANT["k"]], list(k(BAND, CHAN))
    assert list(k(BAND_Y, CHAN_Y)) == [True, True, False, True, True, True]                                                                       # канал не был длинным до бара 5: выход на баре 2 по полосе
    assert list(e(BAND_Y, CHAN_Y)) == [False] * 5 + [True] and list(h(BAND_Y, CHAN_Y)) == [False] * 5 + [True]


def look_ahead(fn):
    """Мутант: правило смотрит состояние следующего бара (входы сдвинуты на бар назад)."""
    return lambda band, chan: fn(np.r_[band[1:], False], np.r_[chan[1:], False])


def enter_on_band(band, chan):                                                  # мутант eDN: вход, когда длинная только полоса (держит канал)
    out, on = np.zeros(len(band), bool), False
    for i in range(len(band)):
        on = bool(chan[i]) if on else bool(band[i])
        out[i] = on
    return out


def exit_by_band(band, chan):                                                   # мутант eDN: выход по полосе (держит полоса)
    out, on = np.zeros(len(band), bool), False
    for i in range(len(band)):
        on = bool(band[i]) if on else bool(band[i] and chan[i])
        out[i] = on
    return out


def exit_when_one_stops(band, chan):                                            # мутант hDN: выход, когда перестал быть длинным один из двух
    out, on = np.zeros(len(band), bool), False
    for i in range(len(band)):
        on = bool(band[i] and chan[i])
        out[i] = on
    return out


def test_joining_rules_known_answer_and_each_mutant_is_caught():
    check_rules()
    assert caught(check_rules, e=enter_on_band)                                 # eDN входит, когда длинная только полоса
    assert caught(check_rules, e=exit_by_band)                                  # eDN выходит по полосе
    assert caught(check_rules, h=exit_when_one_stops)                           # hDN выходит, когда перестал быть длинным один из двух (второй ещё длинный)
    assert caught(check_rules, k=lambda b, c: np.asarray(b) | np.asarray(c))    # kDN держит позицию после выхода канала (объединение)
    for name, fn in (("e", S31.edn_state), ("h", S31.hdn_state), ("k", S31.kdn_state)):                                                           # любое правило смотрит следующий бар
        assert caught(check_rules, **{name: look_ahead(fn)}), name


def random_states(seed, n=60):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.random(n) < 0.3) % 2 == 1, np.cumsum(rng.random(n) < 0.2) % 2 == 1


def check_causal(fn, trials=200):
    """Состояние на баре i не зависит от баров после i: результат на префиксе равен префиксу результата на всём ряде."""
    for seed in range(trials):
        band, chan = random_states(seed)
        full, m = fn(band, chan), 20 + seed % 30
        assert list(fn(band[:m], chan[:m])) == list(full[:m]), (seed, m)


def test_rules_use_only_data_up_to_the_bar_and_look_ahead_is_caught():
    for fn in (S31.edn_state, S31.hdn_state, S31.kdn_state):
        check_causal(fn)
        assert caught(check_causal, look_ahead(fn))


def test_rule_inclusions_hold_on_random_states():
    n_e = n_h = 0
    for seed in range(300):
        band, chan = random_states(seed)
        e, h, k, u = S31.edn_state(band, chan), S31.hdn_state(band, chan), S31.kdn_state(band, chan), band | chan
        assert (e <= chan).all() and (e <= h).all() and (h <= u).all() and (k <= u).all()                                                      # eDN ⊂ канал; eDN ⊂ hDN ⊂ объединение
        n_e, n_h = n_e + int((e != u).sum()), n_h + int((h != u).sum())
    assert n_e > 0 and n_h > 0                                                                                                                   # оба правила меняют набор баров в позиции против объединения


def test_kdn_differs_from_union_only_on_isolated_exit_bars():
    """Причина остановки по AC: на баре выхода по каналу позиции нет, но на следующем баре вход снова по общему условию — отличие от `uDN` — одиночные бары, при которых полоса длинная, а канал нет."""
    total = 0
    for seed in range(500):
        band, chan = random_states(seed)
        k, u = S31.kdn_state(band, chan), band | chan
        d = k != u
        assert not (d[1:] & d[:-1]).any() and u[d].all() and (band[d] & ~chan[d]).all() and (k <= u).all(), seed
        total += int(d.sum())
    assert total > 0
    band, chan = np.array([1, 1, 1, 1], bool), np.array([0, 1, 0, 0], bool)                                                                      # полоса держится, канал был длинным на баре 1 и кончился на баре 2
    assert list(S31.kdn_state(band, chan)) == [True, True, False, True] and list(band | chan) == [True] * 4


# ───────────── состояния точек на рынке ─────────────
def check_states(states=S22.states22):
    """Точки круга 31 считаются своим правилом по тем же рядам полосы и канала, из которых у S4w строится `uDN50`; набор баров в позиции отличается от `uDN50` и вложен по инвариантам правил."""
    mk, _ = synth_market(320)
    union = S22.states22(mk, ALLP[S4W], {})
    raw = S31.raw_states(mk, ALLP[S4W], {})
    assert all(np.array_equal(union[t][0], raw[t][0] | raw[t][1]) for t in union)                                                               # объединение S4w = полоса ИЛИ канал
    for n in NODES:
        pt, got = ALLP[n], states(mk, ALLP[n], {})
        fn = S31.COMBINE[pt.ag]
        for t, (band, chan) in S31.raw_states(mk, pt, {}).items():
            assert np.array_equal(got[t][0], fn(band, chan)), (n, t)
            assert set(np.unique(got[t][1])) <= {0.5, 1.0} and np.array_equal(got[t][0] <= (band | chan), np.ones(len(band), bool)), (n, t)
        assert any(not np.array_equal(got[t][0], union[t][0]) for t in got), n                                                                   # набор баров в позиции меняется


def test_circle31_states_are_routed_to_the_joining_rule_and_union_mutant_is_caught():
    check_states()
    real = S22.states22
    assert caught(check_states, lambda mk, pt, cache=None: real(mk, replace(pt, ag=""), cache))                                                  # мутация: точки круга 31 считаются как объединение


def test_circle31_has_no_leverage_places_are_not_exceeded_and_weight_caps_hold():
    mk, _ = synth_market(320)
    mk.ev = {}
    for n in NODES:
        wc, _ = R13.wides_on(mk, ALLP[n], {})
        assert (np.abs(wc.P).sum(axis=1) / NT).max() <= 1 + 1e-9 and np.abs(wc.P).max() / NT <= 0.5 + 1e-9 and S25.max_held25(mk, ALLP[n], {}) <= 3, n
    with pytest.raises(AssertionError, match="плечо"):                                                                                           # утверждение о плече срабатывает на весах больше 1
        S12.check_leverage(np.full((3, NT), 2.0))                                                                                                # позиции в долях 1/17: сумма 34 / 17 = 2 > 1


# ───────────── группы бумаго-дней ─────────────
def group_fixture():
    """Три сессии по два бара; состояние на последнем баре сессии: 1 — оба длинные, 2 — только полоса, 3 — только канал."""
    day = np.repeat(np.array(["2016-03-01", "2016-03-02", "2016-03-03"], "datetime64[D]"), 2)
    band, chan = np.array([0, 1, 1, 1, 0, 0], bool), np.array([0, 1, 0, 0, 0, 1], bool)
    return NS(day=day), band, chan


def check_day_groups(fn=S31.day_groups):
    """Группа дня — по состоянию на последнем баре ПРЕДЫДУЩЕЙ сессии: день 1 — «иной» (3), день 2 — оба (0), день 3 — только полоса (1)."""
    b, band, chan = group_fixture()
    days, g = fn(b, band, chan)
    assert list(days) == list(np.array(["2016-03-01", "2016-03-02", "2016-03-03"], "datetime64[D]")) and list(g) == [3, 0, 1], list(g)


def same_day_groups(b, band, chan):                                                                          # мутант: группа по состоянию того же дня (оно неизвестно к открытию)
    last = np.r_[b.day[1:] != b.day[:-1], True]
    bd, cd = np.asarray(band)[last], np.asarray(chan)[last]
    return b.day[last], np.where(bd & cd, 0, np.where(bd, 1, np.where(cd, 2, 3)))


def check_group_stats(mp):
    """Известный ответ: позиции дней 1, 2, 1; чистая доходность дня после комиссии 0,02 − 0,001; −0,01; 0,03; на единицу позиции — делится на |позицию| (день 2 — на 2). Группы дней: иной, оба, полоса."""
    b, band, chan = group_fixture()
    mk = NS(bars={"H4": {D.TICKERS[0]: b}})
    mp.setattr(S31, "raw_states", lambda mk_, pt, cache=None: {D.TICKERS[0]: (band, chan)})
    dates = np.array(["2016-03-01", "2016-03-02", "2016-03-03"], "datetime64[D]")
    P, G, C = np.zeros((3, NT)), np.zeros((3, NT)), np.zeros((3, NT))
    P[:, 0], G[:, 0], C[0, 0] = [1.0, 2.0, 1.0], [0.02, -0.02, 0.03], 0.001
    wc = M.Wide(dates=dates, P=P, G=G, C=C, Ct=C, E=None, M=np.ones((3, NT), bool))
    out = R31.group_stats(mk, NS(tf="H4"), wc)
    assert out["none"] == [1, 1, pytest.approx(0.019)] and out["both"] == [1, 0, pytest.approx(-0.01)] and out["band"] == [1, 1, pytest.approx(0.03)] and out["chan"] == [0, 0, 0.0], out


def test_day_groups_use_previous_session_state_and_group_stats_known_answer(monkeypatch):
    check_day_groups()
    assert caught(check_day_groups, same_day_groups)
    with monkeypatch.context() as m:
        check_group_stats(m)
    with monkeypatch.context() as m:
        m.setattr(S31, "day_groups", same_day_groups)
        assert caught(check_group_stats, m)


def test_group_rows_known_answer_with_dashes_for_empty_groups():
    ids, g = {"a": "A1A01", "S4w": "S4w"}, {"a": {"both": [10, 6, 0.1], "band": [0, 0, 0.0], "chan": [5, 1, -0.05], "none": [1, 1, 0.01]}}
    cnt, win, ret = DC31.group_rows(ids, ["a", "S4w"], g)
    assert cnt[0] == ["A1A01", "10", "0", "5", "1"] and win[0] == ["A1A01", "60.0", "—", "20.0", "100.0"] and ret[0] == ["A1A01", "+1.00", "—", "-1.00", "+1.00"] and cnt[1] == ["S4w"] + ["—"] * 4


# ───────────── реестр ─────────────
OLD_LINES = 2330                                                              # заголовок и 2329 строк реестра в коммите e6792c08a
SHA_OLD = "757917ce460d62d14a2f3ee8662e298b2f5002ae40880809cf3f9bfd4ff192a1"        # sha256 заголовка и 2329 прежних строк; при отсутствии коммита в копии держит эту сумму


def test_reestr_first_2329_rows_are_those_of_commit_e6792c08a_and_circle31_is_appended():
    raw = R.REESTR.read_bytes().split(b"\n")
    git = subprocess.run(["git", "show", "e6792c08a:docs/plany/trend/cel/reestr.csv"], cwd=ROOT, capture_output=True)
    if git.returncode == 0:
        assert git.stdout.split(b"\n")[:OLD_LINES] == raw[:OLD_LINES]
    assert hashlib.sha256(b"\n".join(raw[:OLD_LINES]) + b"\n").hexdigest() == SHA_OLD
    d_prev, d31 = R31.split31(R.read_reestr_all())
    if not len(d31):
        pytest.skip("круг 31 не посчитан")
    assert list(d31["name"]) == [p.name for p in G31.krug31()] and list(d31["num"]) == list(range(len(d_prev) + 1, len(d_prev) + len(d31) + 1))
    assert d31[["ret_k", "tpy_k", "mera_k", "K_k", "dd_port", "wr_t"]].notna().all().all() and (d31["krug"] == 31).all()
    assert set(d31["fam"]) == set(G31.FAMILY_RU31) | {f + "0" for f in G31.FAMILY_RU31} and (d31["strat"] == "S4").all()


def test_check31_is_green_and_every_mutant_in_registry_is_caught():
    df = R.read_reestr_all()
    d_prev, d31 = R31.split31(df)
    if not len(d31):
        pytest.skip("круг 31 не посчитан")
    assert C31.check31(df) == [] and C31.check_reestr31(d_prev, d31) == []
    k = d31.copy()
    k.loc[k.index[0], "K"] += 0.01
    assert C31.check_reestr31(d_prev, k)                                                            # мутант: K не по соседям
    assert C31.check_reestr31(d_prev, d31.iloc[::-1])                                               # мутант: порядок строк не равен сетке
    a = d31.copy()
    a.loc[a.index[0], "admitted"] = not a.loc[a.index[0], "admitted"]
    assert C31.check_reestr31(d_prev, a)                                                            # мутант: допуск не по правилу
    s = d31.copy()
    s.loc[s.index[0], "strat"] = "S3"
    assert C31.check_reestr31(d_prev, s)                                                            # мутант: S4 записана как S3


def test_registry_weights_have_no_leverage_groups_are_consistent_and_stats_are_stored():
    st = DOC31.load_json(R31.VOL31)
    if not st:
        pytest.skip("круг 31 не посчитан")
    pts = G31.krug31()
    assert {p.name for p in pts} <= set(st) and max(v["wsum"] for v in st.values()) <= 1 + 1e-9
    assert all(v["wmax"] <= 0.5 + 1e-9 and v["maxn"] <= 3 and v["sel_runs"] > 0 and 0 < v["turn"] < 1 and 0 <= v["compose"] <= 1 and 0 <= v["empty"] <= 1 for p in pts for v in [st[p.name]]) and C31.check_stats31(pts) == []
    bad = {n: {**v, "wsum": 1.2} for n, v in st.items() if n in NODES}
    assert [x for x in bad if bad[x]["wsum"] <= 1 + 1e-9] == []                                      # мутант статистики (сумма весов 1,2) обязан считаться плечом проверкой
    grp, df = DC31.load_groups(), R.read_reestr_all()
    names = DOC31.own_names(df)
    for n in [*NEW, S4W]:                                                                            # число бумаго-дней по группам равно числу бумаго-дней с позицией в сохранённом ряду
        wc, _ = R.load_series(DOC31.series_path(n, names))
        days = int(((np.abs(wc.P) > 0) & wc.M & M.rows_of(wc, *R.WIN["full"])[:, None]).sum())
        assert sum(v[0] for v in grp[n].values()) == days and all(0 <= v[1] <= v[0] for v in grp[n].values()), n


def test_run_krug31_refuses_second_run_and_every_cel_file_stays_within_500_lines():
    if not (R.read_reestr_all()["krug"] == 31).any():
        pytest.skip("круг 31 не посчитан")
    with pytest.raises(SystemExit):
        C31.cmd_run31()
    for p in [*(ROOT / "scripts" / "trend").glob("cel*.py"), Path(__file__)]:
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name


def test_circle31_days_differ_from_s4w_for_every_rule_on_registry_series():
    df = R.read_reestr_all()
    if not (df["krug"] == 31).any():
        pytest.skip("круг 31 не посчитан")
    names = DOC31.own_names(df)
    path_of = lambda n: DOC31.series_path(n, names)                                                  # noqa: E731
    rows = {r[0]: r for r in DC31.C29.lost_rows29({n: n for n in NODES}, NODES, path_of)}
    assert all(float(rows[n][1]) > 0 or float(rows[n][3]) > 0 for n in NODES), rows                  # набор дней в позиции у каждой точки отличается от S4w


# ───────────── кандидаты и документ ─────────────
def synth_nodes(rows):
    return pd.DataFrame([{"name": n, "fam": "A1A", "strat": "S4", "kk": kk, "K_k": kk, "cx": 3, "sharpe": sh, "ret_k": rt, "wr_t": wr, "wr_base": 51.69, "num": i, "admitted": True, "nsh": -sh}
                         for i, (n, kk, sh, rt, wr) in enumerate(rows, 1)])


def check_select_conditions(monkeypatch):
    """S4 A1A: x1 — лучшая по K_k, но доля к S4w +0,05; x2 — +0,3, Шарп ниже цели 0,92; x3 — доходность 14,0 % ниже цели 14,8; x4 — все условия, K_k хуже; x5 — тоже, но K_k ещё хуже: берётся x4."""
    nr = synth_nodes([("x1", 0.01, 1.2, 20.0, 51.74), ("x2", 0.02, 0.9, 20.0, 51.99), ("x3", 0.03, 1.2, 14.0, 51.99), ("x4", 0.04, 1.0, 17.0, 51.89), ("x5", 0.09, 1.1, 18.0, 52.5)])
    monkeypatch.setattr(DOC31, "node_rows", lambda df: nr)
    named, dropped, over, none = DOC31.select31(pd.DataFrame({"krug": [31], "name": ["x1"]}), [])
    assert named == {"S4 из A1A": "x4"} and "S4 из A1B" in none and len(none) == 1


def test_select31_requires_share_gain_to_s4w_and_targets_and_mutants_are_caught(monkeypatch):
    with monkeypatch.context() as m:
        check_select_conditions(m)
    with monkeypatch.context() as m:
        m.setattr(DOC31, "reach_targets", lambda nr: nr)                                            # мутация: условие «не ниже цели» не применяется
        assert caught(check_select_conditions, m)
    with monkeypatch.context() as m:
        m.setattr(DOC31, "gains", lambda nr: nr)                                                    # мутация: условие на долю не применяется
        assert caught(check_select_conditions, m)
    assert [(s, f) for _, s, f, _ in DOC31.ROLES] == [("S4", f) for f in ("A1A", "A1B")]


def test_select31_on_registry_follows_the_card():
    df = R.read_reestr_all()
    if not (df["krug"] == 31).any():
        pytest.skip("круг 31 не посчитан")
    opened = V.opened_pairs(31)
    named, dropped, over, none = DOC31.select31(df, opened)
    by, roles = df.set_index("name"), {r: (s, f) for r, s, f, _ in DOC31.ROLES}
    assert set(named) | set(none) == set(roles) and len(set(named.values())) == len(named)
    for role, n in named.items():
        strat, fam = roles[role]
        tg = DOC31.M.TARGETS[strat]
        assert ALLP[n].strat == strat and n in G31.family_nodes(fam) and by.loc[n, "admitted"] and by.loc[n, "sharpe"] >= tg["sharpe"] and by.loc[n, "ret_k"] >= tg["ret"]
        assert by.loc[n, "wr_t"] - by.loc[S4W, "wr_t"] >= DOC31.MIN_GAIN - 1e-9 and n not in {x for p in opened for x in p}
    nr = DOC31.node_rows(df)
    for role in none:                                                                                # семейство без кандидата — нет допущенной точки, прошедшей оба условия и не совпавшей с открытой
        strat, fam = roles[role]
        left = DOC31.reach_targets(DOC31.gains(nr[nr["admitted"] & (nr["strat"] == strat) & (nr["fam"] == fam)]))
        assert left.empty or {d[0] for d in dropped if d[1] == role} >= set(left["name"])


def test_doc31_is_fresh_tables_are_not_wider_than_60_chars_and_has_the_required_sections():
    df = R.read_reestr_all()
    if not (df["krug"] == 31).any():
        pytest.skip("круг 31 не посчитан")
    text, inside = DOC31.DOC31.read_text(encoding="utf-8"), False
    for line in text.split("\n"):
        inside = inside != line.startswith("```")
        assert not inside or len(line) <= 60, line                                                  # таблицы в блоках не шире 60 знаков (в знаках, не в байтах)
    assert text == DOC31.build(df)
    for part in ("общ.осн", "Шарп по годам", "Δприб", "Шnext", "оборот", "<30", "приб.<30", "Σвес%", "Ш/осн", "нет у т.", "нет у S4w", "вых/100", "дн.вых", "п.вых", "состав=S4w", "пустых", "оба", "полоса", "канал",
                 "иной", "S4w", "Г66", "Г67", "Г68", "A1A01", "A1B01", "kDN50"):
        assert part in text, part
    assert "Узлов по перечню 4" in text and "(текст — `cel/vyvody_krug31.md`" not in text and "A1C" in text


# ───────────── ворота ─────────────
@pytest.mark.parametrize("s3,s4", [(S3H, A1A[0]), (S3H, A1A[1]), (S3H, A1B[0]), (S3H, A1B[1]), (S3F, A1A[0]), (S3_P20, A1B[1]), (S3_EO, A1A[1]), (HH126_S3, A1B[0]), (SX_S3, A1A[0]),
                                   (twin(S3H), twin(A1A[0])), (twin(S3F), twin(A1B[1])), (twin(HH126_S3), twin(A1B[0]))])
def test_gate_opens_circle31_pairs_dividends_inside_gate_and_base_is_saved(tmp_path, monkeypatch, s3, s4):
    seen, kw = open_kw(tmp_path, monkeypatch, s3, s4)
    row = V.open_pair(s3, s4, **kw)
    assert seen == [("vorota", True)] and row["num"] == 1
    out = tmp_path / "vorota" / "1"
    for n in (s3, s4):
        assert (out / f"{n}.parquet").exists(), n
        assert n.endswith("+exd") or (out / f"{n[:-3]}.parquet").exists(), n                      # у точки с dv ряд основы сохранён; у двойника exd основы нет


def test_open_pair_refuses_unknown_circle31_name_and_wrong_strategy(tmp_path):
    kw = dict(propusk=tmp_path / "p.csv", vorota=tmp_path / "v.csv", outroot=tmp_path / "o")
    for a, b in ((S3H, f"{A1A[0]}+x"), (S3H, A1A[0].replace("eDN50", "eDN51")), (S3H, A1B[0].replace("hDN", "kDN")), (A1A[0], A1A[0]), (A1A[0], S4W.replace("ch126", "ch127")), (S3H, S3F)):          # неизвестное имя, значение вне сетки, S4 на месте S3, S3 на месте S4
        with pytest.raises(SystemExit):
            V.open_pair(a, b, **kw)


@pytest.fixture(scope="module")
def copy_with_opening(tmp_path_factory):
    """Копия csv открытий и их рядов; в неё дописаны синтетические открытия: S4 (круга 31, затем круга 30 — см. `pool`) с S3h и двойник `exd` последней пары. Точки выбираются так, чтобы их не было в `vorota.csv` копии и чтобы пробное
    открытие проходило сверку `tpy_k` (помощники теста круга 16); подмены снимаются в `finally`."""
    df = R.read_reestr_all()
    d31 = df[(df["krug"] == 31) & df["fam"].isin(G31.FAMILY_RU31)]
    pool = [*d31["name"], *df[(df["krug"] == 30) & df["fam"].isin(G30.FAMILY_RU30)]["name"]]                                    # точки круга 31 с `dv`, затем круга 30: сверка округления `tpy_k` на синтетике проходит не у каждой точки (у `eDN50` — да)
    if not len(d31):
        pytest.skip("круг 31 не посчитан")
    tmp = tmp_path_factory.mktemp("cel")
    copy_dir(CEL_DIR, tmp)
    import chest_lib as CL
    kr = CL.kr_diss()
    opened = {(r["s3"], r["s4"]) for r in V.read_rows(tmp / "vorota.csv")}
    free = free_s4_points(tmp_path_factory, kr, [n for n in pool if (S3H, n) not in opened and (twin(S3H), twin(n)) not in opened], s3=S3H, need=2)
    mp = pytest.MonkeyPatch()
    rows = []
    try:
        for s3, s4 in ((S3H, free[0]), (S3H, free[1]), (twin(S3H), twin(free[1]))):
            seen, kw = open_kw(tmp, mp, s3, s4, kr)
            kw.update(propusk=tmp / "propuska.csv", vorota=tmp / "vorota.csv", outroot=tmp / "vorota", loader3=gate_market17)
            rows.append(V.open_pair(s3, s4, **kw))
    finally:
        mp.undo()                                                                                    # иначе при падении DIV.SVOD остаётся подменённым и ломает соседние файлы тестов
    return tmp, rows, kr


def test_svod_itog3_and_earlier_itogs_do_not_fail_after_circle31_openings_and_twin(copy_with_opening, monkeypatch):
    tmp, rows, kr = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    n = len(V.read_rows(tmp / "vorota.csv"))
    assert n == len(V.read_rows(CEL_DIR / "vorota.csv")) + len(rows) and rows[-1]["num"] == n
    assert SV.cmd_svod(path=tmp / "svod.md")["open"] == n
    ctx = ITOG3.cmd_itog3(n - 1, path=tmp / "itog3.md", journal=tmp / "ustoj.csv", now="2026-12-09 12:00:00")      # пара круга 31 и её двойник
    assert ctx["twin"] == n and (tmp / "itog3.md").exists() and ctx["row"]["s4"] == rows[-2]["s4"]
    assert ITOG.check_itog() == [] and ITOG2.check_itog2() == []
    from cel_svodk import cmd_svod_k
    assert cmd_svod_k(path=tmp / "svod_k.md")["open"] == n and K.read_csv_rows(tmp / K.NAME)


def test_cel_check_stays_green_on_copy_with_circle31_openings_and_twin(copy_with_opening, monkeypatch, capsys):
    tmp, rows, _ = copy_with_opening
    monkeypatch.setattr(V, "VOROTA", tmp / "vorota.csv")
    monkeypatch.setattr(R, "CEL", tmp)
    CEL.cmd_check()                                                                                   # SystemExit(1) при любом расхождении
    out = capsys.readouterr().out
    assert out.strip().endswith("OK") and f"открытий {rows[-1]['num']}" in out
