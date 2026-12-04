"""Лист В7-H22K: слой K1 — известный ответ g² и F', условие объявления ≤ d, цена дня d, дата цели по календарю на d, отбор событий (Д8), единицы VTBR, фильтр дат свода / сверки / баров,
контроли, маска H22-17. Мутанты подменяют одну функцию слоя; тест-проверка (`check_*`) обязана на мутанте упасть. Мир — `test_gl3v_lgbm_h22k_world` (tmp)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import test_gl3v_lgbm_h22k_world as KW
from models_v2.gl3v.lgbm_h22a import load
from models_v2.gl3v.lgbm_h22g import run
from models_v2.gl3v.lgbm_h22k import bars, devtab, events as EVT, layer, pipeline, weights
from models_v2.gl3v.lgbm_h22k import window as W

CAND = W.CANDS["H22-16.S4K1"]
G = KW.DATES
LN = np.log


def caught(check, monkeypatch, target, mutant):
    """Мутант `target` → `mutant`: проверка `check` обязана упасть (AssertionError)."""
    check()
    with monkeypatch.context() as m:
        m.setattr(*target, mutant)
        with pytest.raises(AssertionError):
            check()


def tiny(announce, d_i=5, g_i=7):
    """Две строки (d, A) и (d+1, A): цель первой — день гэпа g_i (по календарю на d), цены 100, 100,1…; одно событие DPS 5."""
    dates = pd.DatetimeIndex(G[:10])
    close = pd.DataFrame({"ticker": "A", "date": dates, "close": [100.0 + 0.1 * i for i in range(10)]})
    ev = pd.DataFrame({"ticker": ["A"], "dps": [5.0], "announce_pit": [G[announce]], "gap": [G[g_i]]})
    return dates.to_numpy("datetime64[ns]")[[d_i, d_i + 1]], np.array(["A", "A"]), np.array([G[g_i], G[g_i + 1]], "datetime64[ns]"), ev, close


def test_known_answer_g2_and_apply_other_rows_bitwise():
    date, tk, tp, ev, close = tiny(announce=2)
    g = layer.g2_rows(date, tk, tp, ev, close)
    assert g[0] == pytest.approx(LN(1 - 5 / 100.5) ** 2, rel=1e-14) and g[1] == 0.0
    f = np.array([0.5, 0.7])
    out = layer.apply(f, g)
    assert out[0] == pytest.approx(0.5 + g[0], rel=1e-15) and out[1] == f[1] and out.tobytes()[8:] == f.tobytes()[8:]  # не гэп — побитно
    assert np.array_equal(layer.apply(f, np.zeros(2)), f)  # пустой набор — база побитно


def test_dps_not_less_price_gives_zero_not_nan():
    date, tk, tp, ev, close = tiny(announce=2)
    assert layer.g2_rows(date, tk, tp, ev.assign(dps=1e6), close)[0] == 0.0


def test_two_events_same_gap_day_sum_dps():
    date, tk, tp, ev, close = tiny(announce=2)
    two = pd.concat([ev, ev.assign(dps=3.0)], ignore_index=True)
    assert layer.g2_rows(date, tk, tp, two, close)[0] == pytest.approx(LN(1 - 8 / 100.5) ** 2, rel=1e-14)


def test_mutant_event_without_announce_le_d_is_caught(monkeypatch):
    def check():
        date, tk, tp, ev, close = tiny(announce=8)  # объявлено после d (d = сессия 5)
        assert (layer.g2_rows(date, tk, tp, ev, close) == 0.0).all()
        date, tk, tp, ev, close = tiny(announce=5)  # объявлено в день d — известно
        assert layer.g2_rows(date, tk, tp, ev, close)[0] > 0
    caught(check, monkeypatch, (layer, "known_mask"), lambda m: np.ones(len(m), bool))


def test_mutant_price_of_day_d_plus_1_is_caught(monkeypatch):
    def check():
        date, tk, tp, ev, close = tiny(announce=2)
        assert layer.g2_rows(date, tk, tp, ev, close)[0] == pytest.approx(LN(1 - 5 / 100.5) ** 2, rel=1e-14)  # P_d = закрытие сессии 5
    real = layer.price_day
    caught(check, monkeypatch, (layer, "price_day"), lambda close, s: real(close, s.assign(date=s["date"] + pd.Timedelta(days=1))))


def test_target_date_from_visible_calendar_not_panel_and_mutant_is_caught(monkeypatch):
    """d — декабрь 2018, цель — первая сессия 2019: календарь 2019 на d не виден (с 1 января) → NaT; tp панели знает дату."""
    root, _ = KW.shared()
    from models_v2.gl3v.lgbm_h22g import frame as FG
    days, _ = FG.read_calendar(root, W.DEV)
    d = G[KW.G5 - 22]
    assert d.year == 2018
    du = np.array([d.to_datetime64()])

    def check():
        t = layer.target_rows(days, du, np.array([0]))
        assert np.isnat(t[0])
        mid = layer.target_rows(days, np.array([G[1000].to_datetime64()]), np.array([0]))  # внутри года — d + 22 сессии
        assert pd.Timestamp(mid[0]) == G[1022]
    caught(check, monkeypatch, (layer, "target_rows"), lambda days_, du_, codes_: np.array([G[KW.G5].to_datetime64()]))  # «tp из панели»: дата известна


@pytest.fixture(scope="module")
def dev():
    root, _ = KW.shared()
    return pipeline.build(root, W.DEV, CAND)


def row_of(o, tk, i):
    D = o["e"].D
    return int(np.flatnonzero((D["ticker"] == tk).to_numpy() & (D["date"] == G[i]).to_numpy())[0])


def test_pipeline_known_answers_on_world(dev):
    g2, D = dev["k"]["g2"], dev["e"].D
    r1 = row_of(dev, "SBER", 1000 - 22)
    assert g2[r1] == pytest.approx(LN(1 - 5 / KW.P(978)) ** 2, rel=1e-13)  # E1
    assert g2[row_of(dev, "MOEX", 1100 - 22)] == 0.0  # E2: объявлено позже d — PIT
    assert g2[row_of(dev, "LKOH", 1200 - 22)] == 0.0  # E3: только агрегаторы — отобрано
    assert g2[row_of(dev, "VTBR", 1300 - 22)] == pytest.approx(LN(1 - 25 / KW.P(1278)) ** 2, rel=1e-13)  # E4: 0,005 × 5000
    assert g2[row_of(dev, "SBER", KW.G5 - 22)] == 0.0  # E5: цель в следующем году не видна на d
    tc = dev["k"]["target_counts"]
    assert tc["rows"] == len(D) and tc["nat"] > 0 and tc["differs_from_panel"] == 0  # в синтетике нет остановок: различие — только «год не виден»
    assert int((g2 > 0).sum()) == 2 and D["date"].max() <= W.CUT_DEV
    assert np.array_equal(dev["f"][g2 == 0], dev["S"][CAND.base.final][g2 == 0])  # прочие строки побитно базовый ряд


def test_mutant_event_with_panel_date_changes_rows(dev, monkeypatch):
    """«Дата гэпа из фактической панели» при тех же событиях даёт ещё строку E5; слой листа — только по календарю."""
    root, _ = KW.shared()
    D, k = dev["e"].D, dev["k"]
    g_panel = layer.g2_rows(D["date"].to_numpy("datetime64[ns]"), D["ticker"].to_numpy(), D["tp"].to_numpy("datetime64[ns]"), k["ev"], k["close"])
    assert int((g_panel > 0).sum()) == 3 and int((k["g2"] > 0).sum()) == 2
    with monkeypatch.context() as m:
        m.setattr(layer, "target_rows", lambda days, du, codes: D["tp"].to_numpy("datetime64[ns]"))
        assert int((pipeline.k1_inputs(root, W.DEV, dev["e"], dev["P"])["g2"] > 0).sum()) == 3, "MUTANT-CAUGHT"


def test_event_selection_rule_counts_and_mutants(monkeypatch):
    root, _ = KW.shared()
    ev, cnt, _ = EVT.load(root, W.DEV)
    assert sorted(ev["ticker"].tolist()) == ["MOEX", "SBER", "SBER", "VTBR"] and cnt["только_агрегаторы"] == 1  # E3 исключено
    assert cnt["нет_даты_объявления"] == 1 and cnt["не_подтверждено_вторым_источником"] == 1 and cnt["прочитано_до_границы"] == 7
    assert float(ev.loc[ev["ticker"] == "VTBR", "dps"].iloc[0]) == pytest.approx(25.0)  # × 5000
    with monkeypatch.context() as m:
        m.setattr(EVT.K, "strict_set", lambda e, a: e)
        assert "LKOH" in EVT.load(root, W.DEV)[0]["ticker"].tolist(), "MUTANT-CAUGHT: «только агрегаторы» проходит"
    with monkeypatch.context() as m:
        m.setattr(EVT.K, "fix_units", lambda e, f=None: e)
        assert float(EVT.load(root, W.DEV)[0].query("ticker == 'VTBR'")["dps"].iloc[0]) == pytest.approx(0.005), "MUTANT-CAUGHT: DPS без множителя VTBR"


def test_d8_event_with_second_source_not_confirmed_is_not_selected(tmp_path):
    """В7b: строка свода godna_korr = 1, но godna = 0 (`net_istochnika`: второй источник не подтверждён) в слой не входит; godna = 1 входит (Д8: первичное раскрытие или два источника)."""
    rows = [["SBER", "2019-07-10", 5.0, "2019-05-01", 1, "", 1], ["ALRS", "2019-07-10", 6.0, "2019-05-01", 0, "net_istochnika", 1],
            ["LKOH", "2019-07-11", 7.0, "2019-05-01", 0, "reestr_ne_sovpal", 0], ["GAZP", "2019-07-12", 0.0, "2019-05-01", 1, "", 1], ["MGNT", "2019-07-12", 4.0, "", 1, "", 1],
            ["PLZL", "2019-07-13", 3.0, "", 0, "net_daty_obyavleniya", 1]]  # последняя: причина — нет даты объявления, не второй источник
    (tmp_path / "docs/issledovaniya").mkdir(parents=True)
    pd.DataFrame(rows, columns=KW.COLS_SVOD).to_csv(tmp_path / W.SVOD_REL, index=False)
    ev, c = EVT.stream_svod(tmp_path, pd.Timestamp("2022-01-01"))
    assert ev["ticker"].tolist() == ["SBER"]
    assert c["второй_источник_не_подтверждён"] == 1 and c["не_подтверждено_вторым_источником"] == 1 and c["dps_не_больше_0"] == 1 and c["нет_даты_объявления"] == 2


REAL = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
D8_GAP_ROWS = 95  # независимый счёт проверяющего (VERIFY_H22K, замечание 1): строк гэпа по календарю на d при godna = 1


@pytest.mark.skipif(not (REAL / W.SVOD_REL).exists(), reason="нет реального свода (нужен data-root основной копии)")
def test_real_dev_svod_events_are_godna_1_only_and_dev_series_has_95_gap_rows():
    with open(REAL / W.SVOD_REL, encoding="utf-8", newline="") as fh:  # потоком, строка с реестром ≥ 2022 не сохраняется
        bad = {(r["ticker"], r["record_date"]) for r in csv.DictReader(fh) if r["record_date"] and r["record_date"] < "2022-01-01" and r["godna"] != "1"}
    ev, cnt, _ = EVT.load(REAL, W.DEV)
    assert bad and not ({(t, r.strftime("%Y-%m-%d")) for t, r in zip(ev["ticker"], ev["record_date"])} & bad)  # ни одного события с godna = 0 (net_istochnika и др.)
    assert cnt["второй_источник_не_подтверждён"] > 0 and ev["record_date"].max() < W.DEV_END
    for name in W.CANDS:  # ряды dev листа (после `--dev`): строк гэпа по календарю на d
        p = W.Paths(W.CANDS[name])
        S = pd.read_parquet(p.dev_series)
        assert int((S["g2"] > 0).sum()) == D8_GAP_ROWS == json.loads(p.dev_summary.read_text())["gap_rows"], name


def test_gap_date_same_on_dev_and_full_calendar_at_window_edge_and_mutant_t4c5_guard_is_caught(monkeypatch):
    """Реестр 2021-12-31 (не сессия) сразу за последней сессией dev: дата гэпа та же, что при календаре full (иначе dev-часть полного прогона расходится с dev-рядом)."""
    full = np.array(pd.to_datetime(["2021-12-27", "2021-12-28", "2021-12-29", "2021-12-30", "2022-01-10", "2022-01-11"]), "datetime64[ns]")
    dev_cal = full[:4]
    rec = pd.Timestamp("2021-12-31")

    def check():
        assert EVT.gap_date(rec, dev_cal) == EVT.gap_date(rec, full) == pd.Timestamp("2021-12-29")  # T+2: сессия перед последней сессией ≤ реестра
        assert EVT.gap_date(pd.Timestamp("2021-12-29"), dev_cal) == EVT.gap_date(pd.Timestamp("2021-12-29"), full) == pd.Timestamp("2021-12-28")
    caught(check, monkeypatch, (EVT, "gap_date"), lambda r, c: EVT.EV.gap_date(r, c))  # мутант: правило t4c5 с проверкой «реестр позже последней сессии → NaT»
    for r in pd.to_datetime(["2021-12-29", "2021-12-30"]):  # внутри календаря — то же правило, что t4c5
        assert EVT.gap_date(r, dev_cal) == EVT.EV.gap_date(r, dev_cal)
    assert pd.isna(EVT.gap_date(pd.Timestamp("2021-12-20"), dev_cal))  # реестр до начала календаря — гэпа нет


def test_source_classes_and_full_window_counts():
    root, _ = KW.shared()
    ev, cnt, src = EVT.load(root, W.FULL)
    assert set(ev["record_date"]) >= {pd.Timestamp("2022-03-10"), pd.Timestamp("2024-05-15")} and pd.Timestamp("2026-04-15") not in set(ev["record_date"])
    cls = EVT.source_classes(ev, src, EVT.read_end(W.FULL))
    assert set(cls) <= {"первичный", "неагрегатор"} and (cls == "неагрегатор").sum() == 1 and (cls == "первичный").sum() == len(ev) - 1


def test_svod_sverka_bars_filters_and_mutant_without_filter_is_caught(monkeypatch):
    root, _ = KW.shared()
    sv, _ = EVT.stream_svod(root, W.DEV_END)
    assert sv["record_date"].max() < W.DEV_END and (EVT.stream_sverka(root, W.DEV_END) and max(r["record_date"] for r in EVT.stream_sverka(root, W.DEV_END)) < "2022-01-01")
    full, _ = EVT.stream_svod(root, W.FORBIDDEN_FROM)
    assert full["record_date"].max() < W.FORBIDDEN_FROM and full["record_date"].max() >= pd.Timestamp("2024-05-15")  # сентинел 2026-04-15 не прочитан
    c = bars.closes(root, W.DEV, tickers=("SBER",))
    assert c["date"].max() < W.DEV_END and (c["close"] < 1e6).all()  # бар 19:00 (вне основной сессии) не берётся
    assert bars.closes(root, W.FULL, tickers=("SBER",))["date"].max() < W.FORBIDDEN_FROM
    with monkeypatch.context() as m:
        m.setattr(W, "DEV_END", pd.Timestamp("2100-01-01"))
        assert EVT.stream_svod(root, W.DEV_END)[0]["record_date"].max() >= pd.Timestamp("2026-04-15"), "MUTANT-CAUGHT: свод без фильтра"
        assert bars.closes(root, W.DEV, tickers=("SBER",))["date"].max() >= pd.Timestamp("2026-04-01"), "MUTANT-CAUGHT: бары без фильтра"


def test_controls_shift_zero_mutant_and_perm_determinism(dev):
    ev, cal, D = dev["k"]["ev"], dev["k"]["cal"], dev["e"].D
    assert 0 not in W.SHIFTS and len(W.SHIFTS) == 3 and W.NPERM == 19
    assert layer.shift_events(ev, cal, 0)["gap"].equals(ev["gap"])  # сдвиг 0 — те же события: контроль со сдвигом 0 равен K1 (мутант)
    g2 = lambda e: layer.g2_rows(D["date"].to_numpy("datetime64[ns]"), D["ticker"].to_numpy(), dev["k"]["tp"], e, dev["k"]["close"])  # noqa: E731
    for k in W.SHIFTS:
        assert not np.array_equal(g2(layer.shift_events(ev, cal, k)), dev["k"]["g2"]), k
    assert np.array_equal(g2(layer.shift_events(ev, cal, 0)), dev["k"]["g2"])
    a, b = layer.permute_events(ev, cal, 3), layer.permute_events(ev, cal, 3)
    assert a["gap"].equals(b["gap"]) and (a["gap"].dt.year == ev["gap"].dt.year).all() and not a["gap"].equals(layer.permute_events(ev, cal, 4)["gap"])
    assert (layer.permute_events(ev, cal, 5)["announce_pit"] - layer.permute_events(ev, cal, 5)["gap"]).equals(ev["announce_pit"] - ev["gap"])  # объявление сдвинуто вместе
    d5 = layer.delay_announce(ev, cal, 5)
    assert (d5["announce_pit"] >= ev["announce_pit"]).all() and (d5["announce_pit"] > ev["announce_pit"]).any()


def test_h17_weights_one_is_s4_bitwise_and_mask_is_pit_only(dev, monkeypatch):
    e, g2 = dev["e"], dev["k"]["g2"]
    s4 = run.series_of(W.CANDS["H22-16.S4K1"].base, e)["S4"]
    assert np.array_equal(weights.s4_weighted(e, e.D["f3"].to_numpy(), np.ones(len(g2))), s4)  # вложение: вес 1 — S4 побитно
    zero = weights.s4_weighted(e, e.D["f3"].to_numpy(), (g2 == 0).astype(float))
    assert zero.shape == s4.shape and np.isfinite(zero).all()
    root, _ = KW.shared()
    with monkeypatch.context() as m:  # мутант «маска по событиям, объявленным позже d»: строк в маске больше
        m.setattr(layer, "known_mask", lambda mm: np.ones(len(mm), bool))
        assert int((pipeline.k1_inputs(root, W.DEV, e, dev["P"])["g2"] > 0).sum()) == 3, "MUTANT-CAUGHT"
    assert int((g2 > 0).sum()) == 2


def test_devtab_m17_matches_common_and_effect_sign(dev):
    D, f = dev["e"].D, dev["f"]
    assert devtab.m17q(D, f) == pytest.approx(run.m17_of(D, f, run.YEARS_DEV), rel=1e-12)
    assert devtab.eff_mask(D, f, f) == 0.0
    b = dev["S"][CAND.base.final]
    assert np.sign(devtab.eff_mask(D, b * 2.0, b)) == -1  # перепутанный знак: худший кандидат — минус
    assert load.CUT == W.CUT_DEV
