"""Т-005/Т-006, Л33: итог кругов 8–10 (`CEL_ITOG2.md`, `cel.py --itog2`) — известные ответы на синтетике: разбиение по периодам и строка января–февраля 2026 без Шарпа, лучший вариант — по основному
периоду, блочный бутстрап пары воспроизводим по seed, «без бумаги» исключает бумагу из отбора и портфеля, каждый просмотр — строка журнала `ustoj_prosmotry.csv` (только дозапись, строки Л33 итог Т-004 не видит),
календарная шкала «в год» (не сессии / 252); сборка документа из файлов репозитория (к барам ворот не ходит).
Мутации (`caught`: проверка обязана упасть на мутанте и проходить на настоящем коде): лучший вариант выбирается по 2022–2025 или по строке 2026; просмотр не записан в журнал; «без бумаги» оставляет бумагу
в отборе; доходность в год делится на сессии / 252; бутстрап без seed. Тест в сеть и к барам ворот не ходит (синтетика; файлы репозитория читаются)."""
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_grid10 as G10  # noqa: E402
import cel_itog2 as I2  # noqa: E402
import cel_itog2_calc as C2  # noqa: E402
import cel_itog2_gate as G2  # noqa: E402
import cel_itog_calc as CALC  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
from test_trend_cel import caught  # noqa: E402
from test_trend_cel_itog import market  # noqa: E402

KR = pd.Series(0.08, index=pd.date_range("2019-01-01", "2026-03-01"))
SRC = {"S3": "S3-H1-N50-MN-L-f0+lm63top3wNu", "S4": "S4-H4-p40-m3-L-f0+lm63top3wNu"}


def src_pt(s, small=True):
    """Основа точки открытия 29 (отбор трёх сильнейших за 63 сессии); small — окна под синтетику: N = 5 (p = 10), окно отбора 20, две бумаги."""
    pt = G10.all_by_name10()[SRC[s]]
    return replace(pt, a=5 if s == "S3" else 10, lm=20, opts=(("top", 2), ("wts", "N"))) if small else pt


def synth_wide(seed=1, start="2022-01-03", end="2026-02-03", scale=1.0):
    """Дневной Wide (17 бумаг) на сессиях окна ворот: позиция 1 (× scale), случайная доходность; для календарной шкалы и периодов."""
    rng = np.random.default_rng(seed)
    dates = np.array(pd.bdate_range(start, end), dtype="datetime64[D]")
    n = len(dates)
    P = np.full((n, M.NT), scale)
    G = rng.normal(0.0004, 0.01, (n, M.NT)) * scale
    C = np.zeros((n, M.NT))
    C[0] = 0.0005 * scale
    E = np.zeros((n, M.NT))
    E[0] = scale
    return M.Wide(dates=dates, P=P, G=G, C=C, Ct=C.copy(), E=E, M=np.ones((n, M.NT), bool), scale=scale)


# ───────────── периоды: разбиение и строка 2026 ─────────────
def check_periods(wc, wn):
    rows = C2.year_rows(wc, wn, KR)
    names = [r["period"] for r in rows]
    assert names == ["2022", "2023", "2024", "2025", "янв–фев 2026"]
    d = pd.DatetimeIndex(wc.dates)
    win = (d >= "2022-01-03") & (d <= "2026-02-03")
    assert sum(r["n"] for r in rows) == int(win.sum())                                          # периоды не пересекаются и покрывают окно
    assert [r["n"] for r in rows[:4]] == [int(((d.year == y) & win).sum()) for y in (2022, 2023, 2024, 2025)]
    j = rows[-1]
    assert j["n"] == int(((d >= "2026-01-01") & win).sum()) and j["n"] < 30
    assert np.isnan(j["sharpe_c"]) and np.isnan(j["ret_c"]) and np.isfinite(j["sum_c"])         # строка 2026: Шарп не печатается, сумма за период — есть
    assert all(np.isfinite(r["sharpe_c"]) for r in rows[:4])


def test_year_rows_split_windows_and_2026_row_has_no_sharpe():
    w = synth_wide()
    check_periods(w, w)
    v = K.strat_values(w, KR, "S3", "2026")[0]
    assert v["sharpe"] is None and v["mera_k"] is None and v["ret_per"] is not None and v["ntr"] is not None      # доходность за период и сделки — без Шарпа


def test_main_period_window_is_gate_window_and_2022_2025_ends_in_december():
    k = {p[0]: p for p in K.PERIODS}
    assert (k[C2.MAIN][1], k[C2.MAIN][2]) == ("2022-01-03", "2026-02-03") and (k[C2.P25][1], k[C2.P25][2]) == ("2022-01-03", "2025-12-31")
    assert abs(k[C2.MAIN][3] - (4 + 34 / 365)) < 1e-12 and k[C2.P25][3] == 4.0 and k["2026"][3] is None


# ───────────── лучший вариант — по основному периоду ─────────────
KMAP = {"1": {C2.MAIN: {"mera_pair_k": "0.50"}, C2.P25: {"mera_pair_k": "0.30"}, "2026": {"mera_pair_k": ""}},
        "2": {C2.MAIN: {"mera_pair_k": "0.40"}, C2.P25: {"mera_pair_k": "0.60"}, "2026": {"mera_pair_k": ""}},
        "3": {C2.MAIN: {"mera_pair_k": "0.40"}, C2.P25: {"mera_pair_k": "0.20"}, "2026": {"mera_pair_k": ""}}}


def check_best(fn):
    try:
        got = fn(KMAP)
    except ValueError:
        raise AssertionError("выбор по периоду без меры")
    assert got == 2                                                                              # основной период: 0,40 у № 2 и № 3, равенство — раньше


def test_best_variant_is_chosen_by_main_period_and_mutations_are_caught():
    check_best(C2.best_num)
    assert caught(check_best, lambda k: C2.best_num(k, C2.P25))                                  # мутант: выбор по 2022–2025 (даёт № 3)
    assert caught(check_best, lambda k: C2.best_num(k, "2026"))                                  # мутант: выбор по строке 2026 (меры там нет)
    with pytest.raises(ValueError):
        C2.best_num(KMAP, "2026")


def test_best_variant_on_real_files_is_opening_29_by_main_period():
    inp = I2.inputs()
    assert inp["num"] == 29 and C2.best_num(inp["kmap"]) == 29


# ───────────── бутстрап ─────────────
def test_bootstrap_pair_is_reproducible_by_seed_and_unseeded_mutant_is_caught():
    w3, w4 = synth_wide(1, scale=1 / 3), synth_wide(2, scale=1 / 3)

    def check(fn):
        a, b = fn(7), fn(7)
        assert a == b and fn(8) != a                                                              # тот же seed — тот же результат; другой — другой

    boot = lambda seed: C2.bootstrap_pair(w3, w4, KR, seed=seed, repeats=300)  # noqa: E731
    check(boot)
    rng = np.random.default_rng()
    assert caught(check, lambda seed: C2.bootstrap_pair(w3, w4, KR, seed=int(rng.integers(1 << 30)), repeats=300))       # мутант: seed не используется
    b = boot(7)
    assert b["seed"] == 7 and b["block"] == 20 and b["repeats"] == 300 and b["T"] == len(C2.boot_inputs(w3, KR)["ps"]["dates"])
    for s in ("S3", "S4"):
        lo, hi = b[s]["sharpe"]["lo_hi"]
        assert lo < hi and 0 <= b[s]["share_above_zero"] <= 1


def test_bootstrap_point_values_equal_cel_kal_values_on_the_same_series():
    """Точка бутстрапа (тождественные индексы) — те же показатели, что `cel_kal.strat_values` (допуск: округления по бумагам в `ticker_stats`)."""
    w = synth_wide(3, scale=1 / 3)
    bi = C2.boot_inputs(w, KR)
    v = C2.boot_values(bi, "S3", np.arange(bi["T"])[None, :])
    ref = K.strat_values(w, KR, "S3", C2.MAIN)[0]
    assert abs(v["sharpe"][0] - ref["sharpe"]) < 1e-3 and abs(v["ret"][0] - ref["ret_k"]) < 0.02 and abs(v["dd"][0] - ref["dd"]) < 0.2 and abs(v["wr"][0] - ref["wr_t"]) < 0.2
    assert abs(v["mera"][0] - ref["mera_k"]) < 0.01


def test_subset_pair_removes_exactly_the_window_days_and_changes_sharpe():
    w3, w4 = synth_wide(1, scale=1 / 3), synth_wide(2, scale=1 / 3)
    d = pd.DatetimeIndex(w3.dates)
    out = C2.subset_pair(w3, w4, KR)
    assert out["removed"] == int(((d >= "2022-02-21") & (d <= "2022-04-15")).sum()) == 40
    assert out["S3"]["sharpe"] != C2.boot_values(C2.boot_inputs(w3, KR), "S3", np.arange(len(d))[None, :])["sharpe"][0] and out["pair"] == max(out["S3"]["mera"], out["S4"]["mera"])


# ───────────── календарная шкала ─────────────
def check_calendar_scale(fn):
    w = synth_wide(4)
    t = fn(w, C2.MAIN)
    rows = M.rows_of(w, "2022-01-03", "2026-02-03")
    total = float((w.G[rows, 0] - w.C[rows, 0]).sum())
    assert abs(t[0]["contrib"] - total / M.NT / (4 + 34 / 365) * 100) < 1e-9                    # календарных лет 4 + 34/365, не сессии / 252


def ticker_rows_252(wc, key, share=None):
    """Мутант: число лет — сессии / 252."""
    _, start, end, _ = next(p for p in K.PERIODS if p[0] == key)
    rows = M.rows_of(wc, start, end)
    return [{"ticker": t, "share": None, "contrib": float((wc.G[rows, j] - wc.C[rows, j]).sum()) / M.NT / (int(rows.sum()) / 252) * 100, "ntr": 0.0} for j, t in enumerate(D.TICKERS)]


def test_calendar_scale_is_years_not_sessions_over_252_and_mutation_is_caught():
    check_calendar_scale(C2.ticker_rows)
    assert caught(check_calendar_scale, ticker_rows_252)
    w = synth_wide(4)
    r = K.strat_values(w, KR, "S3", C2.MAIN)[0]
    n = int(M.rows_of(w, "2022-01-03", "2026-02-03").sum())
    assert abs(r["ret_k"] - float(np.mean([round(float((w.G[M.rows_of(w, "2022-01-03", "2026-02-03"), j] - w.C[M.rows_of(w, "2022-01-03", "2026-02-03"), j]).sum()) * 100 / (4 + 34 / 365), 2)
                                           for j in range(M.NT)]))) < 1e-9 and n / 252 != 4 + 34 / 365


# ───────────── сделок на бумагу в год (по единичной позиции) ─────────────
def synth_entries():
    """Веса 1/3 (scale = 17/3): три бумаги из 17 по 4 входа в 2022–2025 (вход весит scale) и ещё один вход бумаги 0 в январе 2026; всего 12 входов в 2022–2025 и 13 в основном периоде."""
    w = synth_wide(7, scale=17 / 3)
    w.E[:] = 0.0
    for j in (0, 1, 2):
        w.E[[10, 300, 600, 900], j] = w.scale
    w.E[int(np.searchsorted(w.dates, np.datetime64("2026-01-15"))), 0] = w.scale
    return w


def check_entries_per_ticker_year(fn):
    w = synth_entries()
    assert abs(fn(w, C2.MAIN) - 13 / 17 / (4 + 34 / 365)) < 1e-9                        # 13 входов / 17 бумаг / календарные годы; ни 3 бумаги, ни вес позиции в счёт не входят
    assert abs(fn(w, C2.P25) - 12 / 17 / 4.0) < 1e-9                                    # вход января 2026 в 2022–2025 не попадает


def entries_div_3(wc, key):
    """Мутант: делит на число бумаг в позиции (3), а не на 17."""
    return sum(r["ntr"] for r in C2.ticker_rows(wc, key)) / 3 / next(p for p in K.PERIODS if p[0] == key)[3]


def entries_weighted(wc, key):
    """Мутант: входы с весом позиции (не делятся на scale) — показатель карточки."""
    _, start, end, years = next(p for p in K.PERIODS if p[0] == key)
    return float(wc.E[M.rows_of(wc, start, end)].sum()) / M.NT / years


def test_entries_per_ticker_year_counts_unit_entries_over_17_tickers_and_mutations_are_caught():
    check_entries_per_ticker_year(C2.entries_per_ticker_year)
    assert caught(check_entries_per_ticker_year, entries_div_3)                           # мутант: деление на 3 вместо 17
    assert caught(check_entries_per_ticker_year, entries_weighted)                        # мутант: вес позиции в счётчике
    w = synth_entries()
    card = K.strat_values(w, KR, "S3", C2.MAIN)[0]["tpy_k"]
    assert abs(card - w.scale * C2.entries_per_ticker_year(w)) < 0.06                      # показатель карточки = «на бумагу» × вес позиции 17/3 (с точностью округления до 0,1)


# ───────────── «без бумаги», сдвиги, журнал ─────────────
def check_without_ticker(fn, mk):
    pt, j = src_pt("S3"), D.TICKERS.index("AFLT")
    wc, _, pos = G2.variant_wides(mk, pt)
    wx, _, posx = fn(mk, pt, (j,))
    assert (np.abs(wc.P[:, j]) > 0).any() and not (np.abs(wx.P[:, j]) > 0).any()                 # AFLT торгуется в основе и исключён в варианте
    assert not any(G2.select_excl(mk, pt, (j,))[k][j] for k in G2.select_excl(mk, pt, (j,))) and not np.abs(posx["AFLT"]).any()


def test_variant_wides_equals_wides4_and_without_ticker_leaves_selection_and_portfolio():
    mk = market()
    pt = src_pt("S3")
    a, _, _ = G2.variant_wides(mk, pt)
    b, _ = R4.wides4(mk, pt, None, {})
    assert max(float(np.abs(x - y).max()) for x, y in ((a.P, b.P), (a.G, b.G), (a.C, b.C), (a.E, b.E))) == 0.0 and a.scale == b.scale == 8.5                       # 17 / N, N = 2
    check_without_ticker(G2.variant_wides, mk)
    assert caught(check_without_ticker, lambda mk_, pt_, excl: G2.variant_wides(mk_, pt_, ()), mk)          # мутант: исключение не работает


def test_shifted_points_are_one_step_in_one_parameter():
    s3, s4 = src_pt("S3", False), src_pt("S4", False)
    got3 = [(p, w, t) for p, w, t, _ in G2.shifted_points("S3", s3)]
    assert got3 == [("N канала (M = N)", 50, 25), ("N канала (M = N)", 50, 100), ("число бумаг", 3, 2), ("число бумаг", 3, 4), ("окно отбора", 63, 42), ("окно отбора", 63, 126)]
    for _, _, _, p in G2.shifted_points("S4", s4):
        diff = [f for f in ("a", "b", "lm", "opts") if getattr(p, f) != getattr(s4, f)]
        assert len(diff) == 1
    assert [(p, w, t) for p, w, t, _ in G2.shifted_points("S4", s4)][:4] == [("период ATR p", 40, 20), ("период ATR p", 40, 80), ("множитель m", 3, 2), ("множитель m", 3, 4)]


def check_journal_view(log_fn, tmp):
    j = tmp / "ustoj.csv"
    mk = market()
    wc, wn, _ = G2.variant_wides(mk, src_pt("S3"))
    rows = []
    log_fn(j, rows, "2026-12-06 20:00:00", "S3", "без бумаги", "", "AFLT", "x", wc, wn, KR)
    got = CALC.read_journal_all(j)
    assert len(got) == 1 and got[0]["param"].startswith("Л33: без бумаги") and got[0]["to"] == "AFLT" and rows and got[0]["strat"] == "S3"
    assert CALC.read_journal(j) == []                                                              # итог Т-004 строки Л33 не видит


def test_view_is_written_to_journal_and_unwritten_mutant_is_caught(tmp_path):
    check_journal_view(G2.log_view, tmp_path)

    def silent(journal, rows, now, strat, param, was, to, name, wc, wn, kr):                       # мутант: просмотр посчитан, в журнал не записан
        cp = C2.compact(wc, wn, kr, strat)
        rows.append(G2.journal_row(now, strat, param, was, to, name, cp))
        return cp
    d = tmp_path / "m"
    d.mkdir()
    assert caught(check_journal_view, silent, d)


def synth_bundle(mk):
    return SimpleNamespace(mk=mk, ev={}, market=lambda kind: mk, cache=lambda kind: {})


def test_run_gate_on_synthetic_market_writes_every_view_and_refuses_unreproduced_series(tmp_path, monkeypatch):
    mk = market()
    srcs = {s: src_pt(s) for s in ("S3", "S4")}
    monkeypatch.setattr(G10, "all_by_name10", lambda: {srcs[s].name: srcs[s] for s in srcs})
    pts = {s: SimpleNamespace(name=srcs[s].name + "+exd", src=srcs[s].name) for s in srcs}
    cache = {}
    saved = {}
    for s in srcs:
        wc, wn, _ = G2.variant_wides(mk, srcs[s], (), cache)
        R.save_series(tmp_path / f"{s}.parquet", wc, wn, CALC.L.WIN)
        saved[s] = R.load_series(tmp_path / f"{s}.parquet")
    j = tmp_path / "ustoj.csv"
    gc = G2.run_gate(synth_bundle(mk), KR, pts, saved, j, pd.Timestamp("2026-12-06 20:00:00").to_pydatetime(), log=lambda *a: None)
    n_views = 2 + 2 + 6 + 8 + 2 * 17                                                              # воспроизведение, без выхода, сдвиги S3 и S4, «без бумаги»
    assert len(gc["views"]) == n_views == len(CALC.read_journal_all(j)) and all(r["param"].startswith("Л33: ") for r in CALC.read_journal_all(j))
    assert gc["reproduce_maxdiff"] == {"S3": 0.0, "S4": 0.0} and set(gc["without"]["S3"]) == set(D.TICKERS) and len(gc["shifts"]) == 14
    assert [r["to"] for r in CALC.read_journal_all(j)][-1] == D.TICKERS[-1]
    bad = {s: (saved[s][0], saved["S3" if s == "S4" else "S4"][1]) for s in saved}              # подмена сохранённых рядов — пересчёт не воспроизводит
    j2 = tmp_path / "ustoj2.csv"
    with pytest.raises(SystemExit):
        G2.run_gate(synth_bundle(mk), KR, pts, bad, j2, log=lambda *a: None)


# ───────────── разработка против ворот, DSR ─────────────
def test_dev_vs_gate_splits_dividend_points_and_counts_sign_matches():
    reestr = pd.DataFrame({"name": ["a", "b+dv", "c", "d+exd"], "sharpe": [0.5, 0.4, -0.2, 0.3]})
    rows = [{"s3": "a", "s4": "c", "S3_sharpe": "0.1", "S4_sharpe": "0.3"}, {"s3": "b+dv", "s4": "d+exd", "S3_sharpe": "0.7", "S4_sharpe": "-0.1"}]
    out = C2.dev_vs_gate(reestr, rows)
    assert out[("S3", "без дивидендов")]["n"] == 1 and out[("S3", "с дивидендами")]["n"] == 1 and out[("вместе", "все")]["n"] == 4
    assert out[("вместе", "все")]["same"] == 2 and out[("S4", "без дивидендов")]["same"] == 0 and out[("S4", "с дивидендами")]["same"] == 0


def test_dsr_table_has_both_spreads_and_both_n():
    w = synth_wide(5, scale=1 / 3)
    rows = [{"s3": f"p{i % 2}", "s4": f"q{i}", "S3_sharpe": str(0.2 + 0.1 * i), "S4_sharpe": str(0.3 + 0.05 * i)} for i in range(4)]       # точка p0, p1 открывается по два раза
    out = C2.dsr_table({"S3": w, "S4": w}, rows, 100, KR)
    got = {(x["strat"], x["kind"], x["N"]): x for x in out}
    assert len(out) == 8 and got[("S3", "все открытия", 4)]["trials"] == 4 and got[("S3", "разные точки", 4)]["trials"] == 2 and got[("S4", "разные точки", 104)]["trials"] == 4
    assert got[("S3", "все открытия", 104)]["dsr"] < got[("S3", "все открытия", 4)]["dsr"] and got[("S3", "все открытия", 104)]["N"] == 104     # больше проб — выше порог SR0, ниже DSR


# ───────────── документ из файлов репозитория ─────────────
def test_itog2_document_matches_files_and_does_not_open_gate(monkeypatch):
    def forbidden():
        raise AssertionError("сборка CEL_ITOG2.md и --check не должны открывать бары ворот")
    monkeypatch.setattr(D, "gate", forbidden)
    assert I2.check_itog2() == []
    text = I2.DOC_PATH.read_text(encoding="utf-8")
    assert text.splitlines()[2].startswith("Периоды:") and "## 0. Оговорки" in text and "**Цель не достигнута; взята планка 1.**" in text and "## 3. Чего не хватает до цели" in text
    jr = [r for r in CALC.read_journal_all(I2.JOURNAL) if r["param"].startswith("Л33:")]
    assert len(jr) == 53 and len(CALC.read_journal(I2.JOURNAL)) == 15                                # итог Т-004 по-прежнему видит свои 15 строк


def cells(line):
    return [x.strip() for x in line.strip().strip("|").split("|")]


def test_itog2_document_entries_per_ticker_year_equals_table_2v_totals_and_notes_are_present():
    lines = I2.DOC_PATH.read_text(encoding="utf-8").splitlines()
    num = lambda s: float(s.replace(",", ".").split()[0])  # noqa: E731
    epy = cells(next(x for x in lines if x.startswith("| сделок на бумагу в год")))
    tot = [cells(x) for x in lines if x.startswith("| итого |")]                              # 2в: основной период, затем 2022–2025
    years = (4 + 34 / 365, 4.0)
    assert len(tot) == 2 and epy[0].startswith("сделок на бумагу в год (по единичной позиции")
    for i, (s, col) in enumerate(((0, 3), (0, 6))):                                            # S3, S4: сделок в «итого»
        for p in (0, 1):
            assert abs(num(epy[1 + 2 * i + p]) - num(tot[p][col]) / 17 / years[p]) < 0.051
    text = "\n".join(lines)
    assert "сделок/год с весом позиции (показатель карточки)" in text and "ниже напечатанных" in text and "(4,0)" in text
    assert "Бумага, вошедшая в отбор, берёт позицию сразу" in text and "4 + 4 + 1" in text and "со второго бара первой сессии месяца" in text and "не поднимается" in text
    assert "6. **Прибавка от выхода перед отсечкой в основном арифметическая.**" in text and "двойной моментум `dm63a63top3`" in text


def test_check_catches_journal_and_document_tampering(tmp_path, monkeypatch):
    j, doc = tmp_path / "ustoj.csv", tmp_path / "CEL_ITOG2.md"
    shutil.copy(I2.JOURNAL, j)
    shutil.copy(I2.DOC_PATH, doc)
    monkeypatch.setattr(I2, "JOURNAL", j)
    monkeypatch.setattr(I2, "DOC_PATH", doc)
    assert I2.check_itog2() == []
    lines = j.read_text(encoding="utf-8").splitlines()
    i33 = max(i for i, ln in enumerate(lines) if "Л33:" in ln)                                     # последняя строка Л33 (строки Л35 дописаны после неё)
    j.write_text("\n".join(lines[:i33] + lines[i33 + 1:]) + "\n", encoding="utf-8")                # просмотр Л33 удалён из журнала
    assert any("журнал просмотров" in b for b in I2.check_itog2())
    j.write_text("\n".join(lines) + "\n", encoding="utf-8")
    doc.write_text(doc.read_text(encoding="utf-8").replace("40,8", "40,9", 1), encoding="utf-8")
    assert any("CEL_ITOG2.md не совпадает" in b for b in I2.check_itog2())


def test_cmd_itog2_rebuild_appends_nothing_and_repeat_on_gate_is_refused(tmp_path, monkeypatch):
    j, doc = tmp_path / "ustoj.csv", tmp_path / "CEL_ITOG2.md"
    shutil.copy(I2.JOURNAL, j)
    before, want = j.read_bytes(), I2.DOC_PATH.read_text(encoding="utf-8")
    monkeypatch.setattr(I2, "JOURNAL", j)
    monkeypatch.setattr(I2, "DOC_PATH", doc)

    def forbidden(*a, **k):
        raise AssertionError("пересборка итога 2 не должна открывать бары ворот")
    for obj, name in ((D, "gate"), (I2.D3, "load_market3"), (I2, "calc_gate")):
        monkeypatch.setattr(obj, name, forbidden)
    I2.cmd_itog2()
    assert j.read_bytes() == before and doc.read_text(encoding="utf-8") == want                  # журнал не дописан, документ тот же
    monkeypatch.undo()
    monkeypatch.setattr(I2, "JOURNAL", j)
    monkeypatch.setattr(D, "gate", forbidden)
    with pytest.raises(SystemExit):                                                                  # строки Л33 в журнале есть, кэша нет — повторный счёт отказан до чтения баров
        I2.calc_gate(I2.inputs())
