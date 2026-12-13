"""Т-004, Л26: итог по лучшему открытию — известные ответы на синтетике: «без бумаги» (бумага исключена из отбора и портфеля), сдвиг параметров (каждая точка — строка журнала просмотров,
только дописывание), блочный бутстрап (детерминированность по seed), DSR (сверка с функцией Т-003), Шарп по периодам (окно января–февраля 2026 кончается 03.02.2026), таблица бумаг (единичная позиция),
воспроизведение сохранённого ряда; сборка CEL_ITOG.md из файлов (к барам ворот не ходит).
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): «без бумаги» оставляет бумагу в отборе; сдвиг пишет просмотр не в журнал просмотров; окно января–февраля 2026
захватывает данные после 03.02.2026; пересчёт пары не совпадает с сохранённым рядом. Тест в сеть и к барам ворот не ходит (синтетика; файлы репозитория читаются)."""
import shutil
import sys
from dataclasses import replace
from math import e, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_itog as ITOG  # noqa: E402
import cel_itog_calc as CALC  # noqa: E402
import cel_itog_doc as DOC  # noqa: E402
import cel_itog_doc3 as DOC3  # noqa: E402
import cel_itog_doc5 as DOC5  # noqa: E402
import cel_itog_lib as L  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_sel5 as SEL5  # noqa: E402
import chest_boot as CB  # noqa: E402
import chest_k2 as K2  # noqa: E402
from test_trend_cel import caught  # noqa: E402
from test_trend_cel3 import mk3_from  # noqa: E402
from test_trend_cel5 import p5  # noqa: E402

KR = pd.Series(0.08, index=pd.date_range("2019-01-01", "2026-03-01"))
SPEC3, SPEC4 = ("S3", "H1", 50, 1, "f0"), ("S4", "H4", 40, 3, "f0")


def market(n=600):
    """Три бумаги на часовых барах с 2021-01-04 (окно ворот начинается внутри): AFLT растёт сильнее всех, SBER слабее, ALRS с шумом; индекс не нужен."""
    rng = np.random.default_rng(7)
    t = np.arange(n)
    cl = {"AFLT": 100 * 1.004 ** t * np.exp(0.01 * rng.standard_normal(n)), "SBER": 100 * 1.002 ** t * np.exp(0.01 * rng.standard_normal(n)),
          "ALRS": 100 * np.exp(0.0005 * t + 0.02 * rng.standard_normal(n))}
    mk, days = mk3_from(cl, np.full(n, 100.0), rate_value=0.0, start="2021-01-04")
    return mk


def pair_pts():
    """Пара как у открытия 13: окна абсолютного фильтра 63 (S3) и 126 (S4), N = 2."""
    return {"S3": p5("V", n=2, la=63, spec=SPEC3), "S4": p5("V", n=2, la=126, spec=SPEC4)}


# ───────────── «без бумаги» ─────────────
def check_without(mk):
    pt, sp = pair_pts()["S3"], CALC.spec_of(pair_pts()["S3"])
    j = D.TICKERS.index("AFLT")
    wc, _, sel = CALC.v_wides(mk, pt, sp["n"], sp["mom"], sp["la"])
    wx, _, selx = CALC.v_wides(mk, pt, sp["n"], sp["mom"], sp["la"], excl=(j,))
    assert any(s[j] for s in sel.values()) and (np.abs(wc.P[:, j]) > 0).any()                    # с бумагой: AFLT в отборе и в позиции
    assert not any(s[j] for s in selx.values()) and not (np.abs(wx.P[:, j]) > 0).any()           # без бумаги: нет ни в отборе, ни в позиции
    assert all(s.sum() <= sp["n"] for s in selx.values()) and any(s.sum() == sp["n"] for s in selx.values())   # место занято другой бумагой, отбирается столько же


def test_without_ticker_is_out_of_selection_and_portfolio_and_mutation_is_caught(monkeypatch):
    mk = market()
    check_without(mk)

    def keeps(mk_, n, mom, la, excl=(), flags=None):                                             # мутант: исключённая бумага остаётся в отборе
        return orig(mk_, n, mom, la, (), flags)
    orig = CALC.select_v
    monkeypatch.setattr(CALC, "select_v", keeps)
    assert caught(check_without, mk)


def test_select_v_without_exclusion_equals_circle5_rule_and_far_windows_need_history():
    mk = market()
    pt = pair_pts()["S3"]
    a, b = CALC.select_v(mk, 2, CALC.MOM, 63), SEL5.select_v(mk, pt)
    assert a.keys() == b.keys() and all((a[k] == b[k]).all() for k in a)
    first = sorted(a)[0]
    assert not a[first].any()                                                                    # в первый месяц нет 64 закрытий — никто не отобран


def test_run_without_gives_one_row_per_ticker_and_untouched_ticker_changes_nothing():
    mk = market()
    out = CALC.run_without(mk, KR, pair_pts())
    assert set(out) == {"S3", "S4"} and list(out["S3"]) == list(D.TICKERS)
    pt = pair_pts()["S3"]
    wc, wn, _ = CALC.v_wides(mk, pt, 2, 63, 63)
    base = L.full_ind(wc, wn, KR, "S3")
    assert out["S3"]["MTLR"]["sharpe"] == base["sharpe"] and out["S3"]["MTLR"]["ret"] == base["ret"]      # бумаги нет в рынке — ничего не меняется


# ───────────── сдвиг параметров и журнал ─────────────
def test_shifts_each_point_is_a_journal_row_append_only_and_mutation_is_caught(tmp_path, monkeypatch):
    mk, journal = market(), tmp_path / "ustoj.csv"
    pts = pair_pts()
    rows = CALC.run_shifts(mk, KR, pts, journal, now=pd.Timestamp("2026-12-05 19:00:00"))
    j = CALC.read_journal(journal)
    assert len(rows) == len(j) == 15 and [r["strat"] for r in j] == ["S3"] * 6 + ["S4"] * 9
    assert [(r["param"], r["to"]) for r in j][:3] == [("N канала (M = N)", "25"), ("N канала (M = N)", "100"), ("число бумаг", "3")]
    assert {r["time"] for r in j} == {"2026-12-05 19:00:00"}
    CALC.run_shifts(mk, KR, pts, journal)
    j2 = CALC.read_journal(journal)
    assert len(j2) == 30 and j2[:15] == j                                                        # только дописывание: прежние строки не тронуты

    def writes_elsewhere(path, rows_):                                                           # мутант: просмотр пишется не в журнал просмотров
        orig(tmp_path / "other.csv", rows_)
    orig = CALC.append_journal
    monkeypatch.setattr(CALC, "append_journal", writes_elsewhere)

    def check():
        p = tmp_path / "j2.csv"
        CALC.run_shifts(mk, KR, pts, p)
        assert len(CALC.read_journal(p)) == 15
    assert caught(check)


def test_shifted_variants_change_exactly_one_parameter_by_one_step():
    for strat, pt in pair_pts().items():
        base = (pt.a, pt.b, *CALC.spec_of(pt).values())
        vs = CALC.shifted_variants(strat, pt)
        assert len(vs) == (6 if strat == "S3" else 9)
        for label, was, to, p2, n, mom, la in vs:
            now = (p2.a, p2.b, n, mom, la)
            assert sum(x != y for x, y in zip(base, now)) == 1 and was != to


def test_shift_moves_result_s3_channel_25_differs_from_base():
    mk = market()
    pt = pair_pts()["S3"]
    wc, wn, _ = CALC.v_wides(mk, pt, 2, 63, 63)
    w25, _, _ = CALC.v_wides(mk, replace(pt, a=25), 2, 63, 63)
    assert not np.allclose(wc.P, w25.P)


# ───────────── воспроизведение сохранённого ряда ─────────────
def test_run_gate_reproduces_saved_series_and_refuses_when_series_differ(tmp_path):
    mk, pts = market(), pair_pts()
    saved = {}
    for s, pt in pts.items():
        sp = CALC.spec_of(pt)
        wc, wn, _ = CALC.v_wides(mk, pt, sp["n"], sp["mom"], sp["la"])
        R.save_series(tmp_path / f"{s}.parquet", wc, wn, L.WIN)
        saved[s] = R.load_series(tmp_path / f"{s}.parquet")
    gc = CALC.run_gate(mk, KR, pts, saved, tmp_path / "j.csv", now=pd.Timestamp("2026-12-05 19:00:00"))
    assert gc["reproduce_maxdiff"] == {"S3": 0.0, "S4": 0.0} and len(gc["shifts"]) == 15 and set(gc["without"]["S3"]) == set(D.TICKERS)
    sh = gc["shares"]["S3"]["share"]
    assert sh["AFLT"] > sh["ALRS"] and sum(sh.values()) <= 2.0 + 1e-9                           # самая сильная бумага чаще слабой; отбирается не больше N = 2 бумаг в месяц

    def check(p):
        CALC.run_gate(mk, KR, p, saved, tmp_path / "j_other.csv")
    other = {"S3": p5("V", n=3, la=63, spec=SPEC3), "S4": pts["S4"]}                              # другой N: пересчёт не равен сохранённому ряду
    with pytest.raises(SystemExit):
        check(other)
    assert not (tmp_path / "j_other.csv").exists()                                               # отказ — до записи в журнал


# ───────────── Шарп и доходность по периодам ─────────────
def flat_wide(dates, g):
    n = len(dates)
    z = np.zeros((n, M.NT))
    G = z.copy()
    G[:, 0] = g
    return M.Wide(dates=np.array(dates, dtype="datetime64[D]"), P=z, G=G, C=z.copy(), Ct=z.copy(), E=z.copy(), M=np.ones((n, M.NT), bool))


def test_period_sharpe_known_answer_and_jan_feb_2026_window_ends_on_03_02():
    days = pd.bdate_range("2022-01-03", "2026-02-27")
    rng = np.random.default_rng(3)
    g = rng.normal(0.001, 0.01, len(days)) * M.NT                                                # доходность портфеля = G[:, 0] / 17
    g[days == pd.Timestamp("2026-02-10")] = 5.0                                                  # часовая «ловушка»: день после 03.02.2026
    w = flat_wide(days, g)

    kr0 = pd.Series(0.0, index=KR.index)                                                         # ставка 0: total = excess = net, ответ считается без ставки

    def check(periods=L.PERIODS, win=L.WIN):
        out = L.period_rows(w, w, kr0, periods, win)
        y22 = out[0]
        net = (g / M.NT)[days.year == 2022]
        want = net.mean() * np.sqrt(252) / net.std(ddof=1)                                       # позиций нет: total = net + ставка·cd, excess = net
        assert abs(y22["sharpe_c"] - want) < 1e-9 and y22["n"] == int((days.year == 2022).sum())
        last = out[-1]
        k = (days >= "2026-01-01") & (days <= "2026-02-03")
        assert last["n"] == int(k.sum()) and abs(last["sum_c"] - 100 * (g / M.NT)[k].sum()) < 1e-9 and last["rate"] == 0.0
    check()
    assert L.PERIODS[-1][2] == "2026-02-03" == str(D.LAST["vorota"].date()) and L.WIN[1] == D.LAST["vorota"]
    mut = L.PERIODS[:-1] + [("янв–фев 2026", "2026-01-01", "2026-02-27")]
    assert caught(check, mut, (L.WIN[0], pd.Timestamp("2026-02-27")))                            # мутант: окно захватывает данные после 03.02.2026


def test_full_window_sharpe_matches_cel_metr_and_short_period_has_no_sharpe_below_min_n():
    days = pd.bdate_range("2022-01-03", "2022-03-31")
    w = flat_wide(days, np.random.default_rng(5).normal(0.001, 0.01, len(days)) * M.NT)
    rows = M.rows_of(w, *L.WIN)
    ps = L.port_series(w, rows, KR)
    assert round(L.sharpe_of(ps["ex"], ps["tot"]), 3) == M.sharpe(w, rows, KR)
    assert np.isnan(L.sharpe_of([0.1, 0.2, 0.3], [0.1, 0.2, 0.3], L.MIN_N)) and np.isnan(L.sharpe_of([0.1], [0.1]))


# ───────────── бутстрап и DSR ─────────────
def synth_ps(n=400, seed=11):
    rng = np.random.default_rng(seed)
    net = rng.normal(0.0004, 0.01, n)
    return {"dates": pd.bdate_range("2022-01-03", periods=n), "net": net, "ex": net - 0.0002, "tot": net + 0.0001, "expo": np.full(n, 0.5), "rate": np.full(n, 0.08)}


def test_bootstrap_is_deterministic_by_seed_and_uses_card_parameters():
    ps = synth_ps()
    a, b, c = L.bootstrap(ps, 0.62), L.bootstrap(ps, 0.62), L.bootstrap(ps, 0.62, seed=1)
    assert a == b and a != c
    assert (L.SEED, L.BLOCK, L.REPEATS) == (20261205, 20, 2000) and a["repeats"] == 2000 and a["block"] == 20
    assert a["sharpe_lo"] < a["sharpe"] < a["sharpe_hi"] and 0.0 <= a["share_above_target"] <= a["share_above_zero"] <= 1.0
    idx = CB.block_indices(100, 20, 5, np.random.default_rng(1))
    assert (np.diff(idx[:, :20], axis=1) == 1).all()                                             # блоки — подряд идущие дни, не перемешивание


def test_dsr_equals_chest_k2_on_same_input_and_falls_with_more_trials():
    ps = synth_ps()
    trials = list(np.random.default_rng(2).normal(0.0, 0.3, 17))
    d = L.dsr(ps, trials)
    sr = L.sharpe_of(ps["ex"], ps["tot"])
    sk, ku = K2.moments(ps["ex"])
    want, sr0 = K2.dsr(sr, trials, len(ps["ex"]), sk, ku, n_trials=17)
    assert d["dsr"] == want and d["sr0"] == sr0 and d["N"] == 17 and d["T"] == 400
    assert L.dsr(ps, trials, n_trials=97)["dsr"] < d["dsr"]                                      # больше проб — выше планка SR0 — ниже DSR


# ───────────── дни-выбросы, таблица бумаг, прочее ─────────────
def test_top_days_and_window_removal_known_answer():
    ps = synth_ps(n=100)
    ps["net"] = np.zeros(100)
    ps["net"][[3, 10, 50]] = (0.1, 0.2, 0.3)
    ps["ex"], ps["tot"] = ps["net"].copy(), ps["net"].copy()
    d = L.top_days(ps, 2)
    assert d["dates"] == [str(ps["dates"][50].date()), str(ps["dates"][10].date())] and d["share"] == pytest.approx(0.5 / 0.6)
    w = L.without_window(ps, ps["dates"][9], ps["dates"][11])
    assert w["removed"] == 3 and w["ret"] == pytest.approx(100 * 0.4 / (97 / 252))
    day = L.without_day(ps, ps["dates"][10])
    assert day["removed"] == 1 and day["day_pct"] == pytest.approx(20.0)


def test_ticker_table_uses_unit_position_and_contributions_add_up():
    days = pd.bdate_range("2022-01-03", periods=120)
    n, k = len(days), 8.5
    P = np.zeros((n, M.NT))
    P[:, 0] = k                                                                                  # AFLT: единичная позиция, вес k = 17/2
    G = np.zeros((n, M.NT))
    G[:, 0] = k * np.where(np.arange(n) % 2 == 0, 0.01, -0.004)
    w = M.Wide(dates=days.values.astype("datetime64[D]"), P=P, G=G, C=np.zeros((n, M.NT)), Ct=np.zeros((n, M.NT)), E=np.zeros((n, M.NT)), M=np.ones((n, M.NT), bool), scale=k)
    t = L.ticker_table(w, M.rows_of(w, *L.WIN), {"AFLT": 1.0})
    a, z = t[0], t[1]
    assert a["expo"] == pytest.approx(100.0) and a["dd"] < 0 and not np.isnan(a["sharpe"]) and np.isnan(z["sharpe"]) and np.isnan(z["wr"]) and z["contrib"] == 0.0
    ps = L.port_series(w, M.rows_of(w, *L.WIN), KR)
    assert sum(r["contrib"] for r in t) == pytest.approx(L.ret_of(ps["net"]))


def test_commission_doubling_and_misc_helpers():
    days = pd.bdate_range("2022-01-03", periods=5)
    w = flat_wide(days, np.zeros(5))
    w.C[:, 0] = 0.001
    assert (L.scaled(w, 2.0).C[:, 0] == 0.002).all() and (w.C[:, 0] == 0.001).all()
    assert [L.ses(x) for x in (1, 21, 63, 126, 11, 112)] == ["1 сессия", "21 сессия", "63 сессии", "126 сессий", "11 сессий", "112 сессий"]
    assert L.spearman([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(1.0) and np.isnan(L.spearman([1, 2], [1, 2]))
    assert ITOG.best_num([{"num": "1", "mera_pair_t": "0.9"}, {"num": "2", "mera_pair_t": "0.8"}, {"num": "3", "mera_pair_t": "0.8"}]) == 2


# ───────────── сборка документа из файлов репозитория ─────────────
def test_itog_document_matches_files_without_reading_gate_bars(monkeypatch):
    def forbidden():
        raise AssertionError("сборка CEL_ITOG.md и --check не должны открывать бары ворот")
    monkeypatch.setattr(D, "gate", forbidden)
    assert ITOG.check_itog() == []
    text = ITOG.DOC_PATH.read_text(encoding="utf-8")
    assert text.splitlines()[2] == "## 0. Оговорки" and "**Цель не достигнута.**" in text and "разных конфигураций 889" in text
    rr = R.read_reestr().set_index("name", drop=False)
    assert DOC.dup_count(rr) == 4 and len(rr) == 893 and len(CALC.read_journal(ITOG.JOURNAL)) == 15


def test_check_catches_journal_and_document_tampering(tmp_path, monkeypatch):
    j = tmp_path / "ustoj.csv"
    shutil.copy(ITOG.JOURNAL, j)
    monkeypatch.setattr(ITOG, "JOURNAL", j)
    assert ITOG.check_itog() == []
    j.write_text(j.read_text(encoding="utf-8").replace(",S3,", ",S4,", 1), encoding="utf-8")        # подменена стратегия в строке журнала
    assert any("журнал просмотров" in b for b in ITOG.check_itog())
    doc = tmp_path / "CEL_ITOG.md"
    doc.write_text(ITOG.DOC_PATH.read_text(encoding="utf-8").replace("889", "888", 1), encoding="utf-8")
    monkeypatch.setattr(ITOG, "DOC_PATH", doc)
    assert any("CEL_ITOG.md не совпадает" in b for b in ITOG.check_itog())


def test_section5_family_mask_splits_af_and_verdict_rule():
    rr = pd.DataFrame({"name": ["a+sw1", "b+cs1", "c+cs2", "d"], "fam": ["AF", "AF", "AF", "W"]}, index=["a+sw1", "b+cs1", "c+cs2", "d"])
    assert list(DOC5.family_mask(rr, ["AF:+cs"])) == [False, True, True, False] and list(DOC5.family_mask(rr, ["W", "AF:+sw"])) == [True, False, False, True]
    assert DOC5.verdict(0.7, 0.01) == "помогает" and DOC5.verdict(0.3, 0.1) == "не помогает" and DOC5.verdict(0.5, 0.1) == "смешанно" and DOC5.verdict(0.9, -0.1) == "смешанно"


# ───────────── Л27: оговорки независимой проверки ─────────────
def test_short_period_has_dash_instead_of_sharpe_and_annual_return_and_mutation_is_caught(monkeypatch):
    days = pd.bdate_range("2022-01-03", "2025-12-31").append(pd.date_range("2026-01-08", "2026-02-03"))          # в январе–феврале 2026 — 27 сессий
    g = np.random.default_rng(9).normal(0.001, 0.01, len(days)) * M.NT
    w = flat_wide(days, g)
    kr0 = pd.Series(0.0, index=pd.date_range("2019-01-01", "2026-03-01"))

    def check():
        out = L.period_rows(w, w, kr0)
        last, k = out[-1], days >= "2026-01-01"
        assert last["n"] == 27 == int(k.sum())
        assert all(np.isnan(last[x]) for x in ("sharpe_c", "sharpe_n", "ret_c", "ret_n"))                      # годовых чисел за 27 сессий нет
        assert abs(last["sum_c"] - 100 * (g / M.NT)[k].sum()) < 1e-9                                           # сумма за период — есть
        assert not np.isnan(out[0]["sharpe_c"]) and not np.isnan(out[0]["ret_c"])                              # длинный период считается
        text = DOC3.sec3d({"periods": {"S3": out, "S4": out}})
        line = next(x for x in text if x.startswith("| янв–фев 2026"))
        assert "| — | — | — (сумма " in line and f"(сумма {DOC3.f(last['sum_c'])} %)" in line
        assert "—" not in next(x for x in text if x.startswith("| 2022 |"))
    check()
    monkeypatch.setattr(L, "MIN_N", 5)                                                                          # мутант: прежний порог — годовой Шарп за 27 сессий
    assert caught(check)


def dsr_by_hand(sr_ann, trials, t, skew, kurt, n):
    """DSR по формуле Бейли — Лопес де Прадо без `chest_k2`: SR0 = √V·z(N) (год), шкала дня — деление на √252."""
    nd, g = NormalDist(), 0.5772156649015329
    sr0 = sqrt(float(np.var(trials, ddof=1))) * ((1 - g) * nd.inv_cdf(1 - 1 / n) + g * nd.inv_cdf(1 - 1 / (n * e)))
    sr, s0 = sr_ann / sqrt(252), sr0 / sqrt(252)
    return nd.cdf((sr - s0) * sqrt(t - 1) / sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)), sr0


def test_dsr_with_906_trials_known_answer_two_variance_variants_and_mutation_is_caught():
    ps = synth_ps()
    rng = np.random.default_rng(4)
    gate, dev = list(rng.normal(0.0, 0.35, 17)), list(rng.normal(0.7, 0.45, 445))
    sr, (sk, ku) = L.sharpe_of(ps["ex"], ps["tot"]), K2.moments(ps["ex"])

    def check(fn):
        for trials in (gate, dev):
            d = fn(ps, trials, 906)
            want, sr0 = dsr_by_hand(sr, trials, len(ps["ex"]), sk, ku, 906)
            assert d["N"] == 906 and abs(d["dsr"] - want) < 1e-12 and abs(d["sr0"] - sr0) < 1e-12
        assert fn(ps, dev, 906)["var"] > fn(ps, gate, 906)["var"] and fn(ps, dev, 906)["dsr"] < fn(ps, gate, 906)["dsr"] < L.dsr(ps, gate)["dsr"]
    check(lambda p, t, n: L.dsr(p, t, n_trials=n))
    assert caught(check, lambda p, t, n: L.dsr(p, t))                                                           # мутант: N = число проб в списке, а не 906


def test_document_has_p16_remarks_and_906_rows_match_checker():
    text = ITOG.DOC_PATH.read_text(encoding="utf-8")
    cell = lambda s, v: float(next(x for x in text.splitlines() if x.startswith(f"| {s} | 906 ({v}) |")).split("|")[-2])  # noqa: E731
    assert [round(cell(s, v), 3) for s, v in (("S3", "ворота"), ("S3", "разработка"), ("S4", "ворота"), ("S4", "разработка"))] == [0.020, 0.003, 0.175, 0.010]
    for frag in ("0,61 (S3) и 0,64 (S4)", "107,8 %", "24.03.2022, 25.03.2022, 28.03.2022", "Шарп S4 -0,213", "S3 0,151", "S4 0,189", "**Дивиденды** не учтены", "наименьшая мера среди 17 открытий",
                 "N = 906 — 889 различных точек разработки", "13.7 % (S3) и 45.5 % (S4)", "просадка ПОРТФЕЛЯ S4 -33.9 % глубже цели -28.0 %", "0.24 у S3 и 0.02 у S4",
                 "ATR(40) считается по такой смеси", "включая выходные", "бары не перечитывались", "Сама же пара названа лучшей среди 17 открытых"):
        assert frag in text, frag
    assert sum(x.startswith("| янв–фев 2026 | 27 |") and "| — | — | — (сумма " in x for x in text.splitlines()) == 2


def test_cmd_itog_rebuild_appends_nothing_and_reads_no_bars(tmp_path, monkeypatch):
    j, doc = tmp_path / "ustoj.csv", tmp_path / "CEL_ITOG.md"
    shutil.copy(ITOG.JOURNAL, j)
    before, want = j.read_bytes(), ITOG.DOC_PATH.read_text(encoding="utf-8")

    def forbidden(*a, **k):
        raise AssertionError("пересборка итога не должна открывать бары ворот и считать пару заново")
    monkeypatch.setattr(ITOG, "JOURNAL", j)
    monkeypatch.setattr(ITOG, "DOC_PATH", doc)
    for obj, name in ((D, "gate"), (ITOG.D3, "load_market3"), (ITOG, "calc_gate")):
        monkeypatch.setattr(obj, name, forbidden)
    with monkeypatch.context() as m:
        m.setattr(ITOG, "CACHE", tmp_path / "net.json")                                                         # мутант: кэша нет — пошёл бы на бары
        with pytest.raises(AssertionError):
            ITOG.cmd_itog()
    ITOG.cmd_itog()
    assert j.read_bytes() == before and doc.read_text(encoding="utf-8") == want                                # журнал не дописан, документ тот же
