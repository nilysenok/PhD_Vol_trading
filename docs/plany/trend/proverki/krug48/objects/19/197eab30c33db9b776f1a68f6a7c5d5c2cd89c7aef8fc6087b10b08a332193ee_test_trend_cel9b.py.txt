"""Т-005, Л31а: правки по замечаниям П18 до открытия пар с дивидендами. Каждый пункт — тест, красный до правки.
1. Открытие пары с дивидендами сохраняет ряд зачислений и ряд точки-основы без дивидендов; `vorota_bd.csv` (три периода Т-006); `--svod` — строка «без дивидендов»; точки без дивидендов не меняются.
2. VTBR: размер дивиденда свода — в единицах до консолидации 5000:1 (множитель из `data/corporate_actions.csv`); проверка правдоподобия дивиденд / закрытие накануне при загрузке (Bundle).
3. runA: окна двух событий перекрываются — бар на закрытии последнего дня с дивидендом всё равно закрыт, дивиденд не зачисляется.
4. Сделки в строках периодов `vorota_k.csv`: вход в первый день окна не теряется, если окно начинается не с первого дня ряда; пересборка `--kal-vorota`.
Мутации (`caught`): множитель единиц отсутствует; проверка правдоподобия отключена; окно runA без закрытия на отсечке; первый день окна отбрасывается всегда; ряд основы берёт дивиденды.
Тест в сеть и к барам позже 30.12.2021 не ходит (синтетика; файлы репозитория читаются)."""
import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "trend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_bd as BD  # noqa: E402
import cel_dannye as D  # noqa: E402
import cel_div as DIV  # noqa: E402
import cel_grid9 as G9  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_kalchk as KC  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_svodk as SK  # noqa: E402
import cel_vorota as V  # noqa: E402
from test_trend_cel3 import mk3_from  # noqa: E402
from test_trend_cel9 import PR, TAX, caught, day_gain, one_ticker, synth_gate_market  # noqa: E402
from test_trend_cel_kal import ENTRIES, KR, synth_dates, synth_wide  # noqa: E402

HEAD_SVOD = "ticker,record_date,dps_rub,announce_pit,godna,prichina,godna_korr\n"


# ───────────── п. 2: VTBR — единицы дивиденда ─────────────
def test_vtbr_unit_constant_matches_the_row_of_corporate_actions():
    with open(ROOT / "data" / "corporate_actions.csv", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["ticker"] == "VTBR" and r["status"] == "provider_adjusted"]
    assert len(rows) == 1 and "5000:1" in rows[0]["kind"]
    assert DIV.UNIT_FIX["VTBR"] == (np.datetime64(rows[0]["date"]), 5000.0)                       # константа кода — та же дата и тот же коэффициент, что в строке файла


def vtbr_svod(tmp_path):
    p = tmp_path / "svod.csv"
    p.write_text(HEAD_SVOD + "VTBR,2019-06-20,0.001098,2019-05-01,1,,1\nSBER,2019-06-20,10.0,2019-05-01,1,,1\nVTBR,2024-07-10,0.001,2024-06-01,1,,1\nVTBR,2024-07-25,5.0,2024-06-01,1,,1\n",
                 encoding="utf-8")
    return p


def check_vtbr_units(tmp_path):
    p = vtbr_svod(tmp_path)
    dev = DIV.read_svod("razrabotka", p)
    assert dict(zip(dev["ticker"], dev["dps"])) == {"VTBR": pytest.approx(0.001098 * 5000), "SBER": 10.0}      # у VTBR цены — после консолидации, дивиденд — в прежних единицах: × 5000
    with D.gate():
        gate = DIV.read_svod("vorota", p)
    assert gate["dps"].tolist() == pytest.approx([0.001098 * 5000, 10.0, 0.001 * 5000, 5.0])             # реестр раньше 15.07.2024 — множитель; позже — свод уже в новых единицах


def test_vtbr_dividend_is_scaled_by_5000_for_registers_before_the_consolidation(tmp_path):
    check_vtbr_units(tmp_path)


def test_vtbr_unit_mutation_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(DIV, "UNIT_FIX", {})                                                       # мутация: множителя нет
    assert caught(check_vtbr_units, tmp_path)


def bundle_with_dps(dps):
    mk, ev, _ = one_ticker(PR)                                                                     # закрытие накануне дня отсечки — 100
    cal = mk.cal["D"]
    svod = pd.DataFrame([("AFLT", pd.Timestamp(cal[7]), dps, pd.Timestamp(cal[2]), 1, 1)], columns=DIV.COLS)
    return mk, svod, str(cal[7])[:10]


def check_plausible():
    for dps in (0.05, 40.0):                                                                       # границы 0,05 % и 40 % — допустимы
        mk, svod, _ = bundle_with_dps(dps)
        R9.Bundle(mk, "razrabotka", svod)
    for dps in (0.04, 40.1, 1e-6, 0.0003):                                                         # 0,04 %, 40,1 %; 1,3–6 % → 0,0003 % — ошибка VTBR до правки
        mk, svod, rec = bundle_with_dps(dps)
        try:
            R9.Bundle(mk, "razrabotka", svod)
        except ValueError as e:
            assert "AFLT" in str(e) and rec in str(e)                                              # имя бумаги и дата реестра
        else:
            raise AssertionError(f"дивиденд {dps} при цене 100 принят молча")


def test_implausible_dividend_to_price_ratio_is_an_explicit_error_at_load():
    check_plausible()


def test_plausibility_mutation_is_caught(monkeypatch):
    monkeypatch.setattr(DIV, "check_events", lambda mk, ev: None)                                  # мутация: проверки нет — абсурдный дивиденд проходит молча
    assert caught(check_plausible)


def test_real_development_svod_is_plausible_after_the_unit_fix_and_vtbr_fails_without_it(monkeypatch):
    """Разработка (≤ 30.12.2021): все строки свода после множителя в пределах 0,05 % … 40 % к закрытию накануне (реальные бары разработки, через Bundle); без множителя — явная ошибка по VTBR."""
    import cel_cmd7 as C7
    mk, _ = C7.market7()
    b = R9.Bundle(mk)                                                                              # исключения нет
    assert max(e["record"].max() for e in b.ev.values()) <= pd.Timestamp("2021-12-30")
    monkeypatch.setattr(DIV, "UNIT_FIX", {})
    try:
        R9.Bundle(mk)
    except ValueError as e:
        assert "VTBR" in str(e)
    else:
        raise AssertionError("VTBR без множителя единиц принят молча")


# ───────────── п. 3: runA при перекрытии окон ─────────────
def two_events_market():
    prices = [100.0] * 6 + [90.0] * 5 + [80.0] * 19                                                # отсечки: день 6 (дивиденд 10) и день 11 (дивиденд 8)
    mk, _ = mk3_from({"AFLT": np.asarray(prices)}, np.asarray(prices))
    cal = mk.cal["D"]
    df = pd.DataFrame([("AFLT", pd.Timestamp(cal[7]), 10.0, pd.Timestamp(cal[2]), 1, 1), ("AFLT", pd.Timestamp(cal[12]), 8.0, pd.Timestamp(cal[4]), 1, 1)], columns=DIV.COLS)
    return mk, DIV.events_by_ticker(df, cal)                                                       # окно 1: дни 3–5; окно 2 (объявление в дне 4): дни 5–10 — перекрытие на дне 5


def check_run_a_overlap(make=DIV.event_masks):
    mk, ev = two_events_market()
    ma = make(DIV.with_dividends(mk, ev, True), ev, "runA")
    for kind in ("close", "next"):
        g = day_gain(ma, np.ones(30 * 9), kind)
        assert g[6] == 0.0 and g[11] == 0.0                                                        # ни падения, ни дивиденда на гэпе: на закрытии последнего дня с дивидендом позиции нет
    pos = M.bar_series(ma.bars["H1"]["AFLT"], np.ones(30 * 9))["pos"]
    assert pos[6] == pytest.approx(8 / 9) and pos[7:11].tolist() == [1.0] * 4                       # второе окно держит позицию со второго бара дня 6; день 11 — снова вне позиции до следующего бара


def test_run_a_overlapping_windows_still_exit_at_close_of_each_last_cum_day():
    check_run_a_overlap()


def test_run_a_overlap_mutation_is_caught():
    def old_masks(mk, ev, kind):
        """Прежняя логика: бар отсечки оставался в позиции, если его захватывало окно соседней выплаты."""
        from dataclasses import replace as rp
        m = DIV.event_masks(mk, ev, kind)
        b = m.bars["H1"]["AFLT"]
        cm = b.cm.copy()
        cm[5 * 9 + 8] = 1.0
        xc = b.xc.copy()
        xc[5 * 9 + 8] = 0.0
        return rp(m, bars={tf: {"AFLT": rp(b, cm=cm, xc=xc) if tf == "H1" else per["AFLT"]} for tf, per in m.bars.items()})
    assert caught(check_run_a_overlap, old_masks)


def test_run_b_overlap_keeps_holding_and_credits_both_dividends():
    mk, ev = two_events_market()
    mb = DIV.event_masks(DIV.with_dividends(mk, ev, True), ev, "runB")
    g = day_gain(mb, np.ones(30 * 9))
    assert g[6] == pytest.approx(np.log((90 + 10 * TAX) / 100), abs=1e-12) and g[11] == pytest.approx(np.log((80 + 8 * TAX) / 90), abs=1e-12)


# ───────────── п. 4: сделки периодов ─────────────
def entries_at(*idx):
    return tuple(idx)


def test_first_day_entry_of_a_window_that_does_not_start_the_series_is_counted():
    w = synth_wide(entries=entries_at(10, 400, 700, 900, 1100, 1200, 1210))                          # 1200 — первая сессия 2026 года, 1210 — ещё один вход
    v = K.strat_values(w, KR, "S3", "2026")[0]
    assert v["ntr"] == 2.0                                                                            # вход в первый день окна не теряется (до правки — 1,0)
    assert K.strat_values(w, KR, "S3", "2022_2025")[0]["ntr"] == 5.0 and K.strat_values(w, KR, "S3", "2022_2026")[0]["ntr"] == 7.0      # окна с начала ряда — прежнее число


def test_series_first_day_entry_stays_dropped_in_main_periods_like_the_main_indicator():
    w = synth_wide(entries=entries_at(0, 400, 700, 900, 1100))                                      # вход в первый день ряда — как в основном показателе (`ticker_rows`: `E[1:]`) не считается
    assert K.strat_values(w, KR, "S3", "2022_2026")[0]["ntr"] == 4.0 and K.strat_values(w, KR, "S3", "2022_2025")[0]["ntr"] == 4.0
    rows = M.rows_of(w, "2022-01-03", "2026-02-03")
    assert float(w.E[rows, 0][1:].sum()) == K.stats_kal(w, rows, 4.0)["ntr"]                         # то же число, что у `cel_metr.ticker_rows`


def test_first_day_mutation_is_caught(monkeypatch):
    def check():
        w = synth_wide(entries=entries_at(400, 1200, 1210))
        assert K.strat_values(w, KR, "S3", "2026")[0]["ntr"] == 2.0
    check()
    orig = K.stats_kal

    def mutant(w, rows, years, min_n=30):
        w2 = replace(w, E=np.where(np.arange(len(w.E))[:, None] == int(np.flatnonzero(rows)[0]), 0.0, w.E))                  # мутация: вход первого дня окна обнулён
        return orig(w2, rows, years, min_n)
    monkeypatch.setattr(K, "stats_kal", mutant)
    assert caught(check)


def test_rebuild_k_rewrites_ntr_only_and_reports_changed_cells(tmp_path):
    vorota = tmp_path / "vorota.csv"
    rows = K.read_csv_rows(R.CEL / "vorota.csv")[:1]
    with open(vorota, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    kfile = tmp_path / K.NAME
    kr = pd.Series(0.08, index=pd.date_range("2020-01-01", "2026-03-01"))
    assert K.backfill_k(vorota, kfile, R.CEL / "vorota", kr) == 1
    good = kfile.read_text(encoding="utf-8")
    krows = K.read_csv_rows(kfile)
    want = krows[2]["S3_ntr"]
    assert krows[2]["period"] == "2026"
    krows[2]["S3_ntr"] = "9"                                                                         # прежнее (неверное) значение
    with open(kfile, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=K.HEAD)
        w.writeheader()
        w.writerows(krows)
    changed = K.rebuild_k(vorota, kfile, R.CEL / "vorota", kr)
    assert changed == [("1", "2026", "S3_ntr", "9", want)] and kfile.read_text(encoding="utf-8") == good
    assert K.rebuild_k(vorota, kfile, R.CEL / "vorota", kr) == []                                  # повтор — без изменений


# ───────────── п. 1: ряды зачислений и точки без дивидендов при открытии ─────────────
S3_DV, S4_DVS = "S3-H1-N50-MN-L-f0+dv", "S4-H4-p40-m3-L-f0+dvs"
S3_BASE, S4_BASE = "S3-H1-N50-MN-L-f0", "S4-H4-p40-m3-L-f0"
S3_PLAIN, S4_PLAIN = "S3-H1-N50-MN-L-f0+lm63top3wNu", "S4-H4-p40-m3-L-f0+lm63top3wNu"        # точки без дивидендов (круг 4: отбор бумаг)
KR_SYN = pd.Series(0.08, index=pd.date_range("2020-01-01", "2026-03-01"))


def open_pair(tmp_path, monkeypatch, s3, s4, svod_text=HEAD_SVOD + "AFLT,2023-05-10,8.0,2023-04-01,1,,1\n"):
    (tmp_path / "propuska.csv").write_text(f"data,s3,s4,proveril\n06.12.2026,{s3},{s4},P-1\n", encoding="utf-8")
    svod = tmp_path / "svod.csv"
    svod.write_text(svod_text, encoding="utf-8")
    monkeypatch.setattr(DIV, "SVOD", svod)
    kw = {"propusk": tmp_path / "propuska.csv", "vorota": tmp_path / "vorota.csv", "outroot": tmp_path / "vorota", "loader": None, "loader3": synth_gate_market, "kr": KR_SYN}
    return V.open_pair(s3, s4, **kw), tmp_path / "vorota" / "1"


def test_opening_saves_dividend_credits_and_base_series_and_bd_rows(tmp_path, monkeypatch):
    row, d = open_pair(tmp_path, monkeypatch, S3_DV, S4_DVS)
    for name in (S3_DV, S4_DVS):
        assert (d / f"{name}.parquet").exists() and (d / f"{name}.zach.parquet").exists()          # ряд точки и отдельный ряд зачислений дивидендов по дням
    for name in (S3_BASE, S4_BASE):
        assert (d / f"{name}.parquet").exists()                                                    # ряд основы без дивидендов
    wc, wn = R.load_series(d / f"{S3_DV}.parquet")
    zc, zn = R.load_series(d / f"{S3_DV}.zach.parquet")
    bc, bn = R.load_series(d / f"{S3_BASE}.parquet")
    j = D.TICKERS.index("AFLT")
    assert abs(zc.G).sum() > 0 and abs(zn.G).sum() > 0 and (zc.G[:, [k for k in range(M.NT) if k != j]] == 0).all()      # дивиденд есть, только у AFLT
    assert np.allclose(wc.G - zc.G, bc.G, atol=1e-12) and np.allclose(wn.G - zn.G, bn.G, atol=1e-12)    # доходность точки минус зачисления = доходность основы (сигнал dv — на сырых ценах)
    assert (bc.G != wc.G).any() and np.array_equal(bc.P, wc.P)                                      # без дивидендов числа другие, позиции те же
    krows = BD.read_bd(tmp_path / BD.NAME)
    assert [(r["num"], r["period"]) for r in krows] == [("1", p[0]) for p in K.PERIODS] and {r["S3_base"] for r in krows} == {S3_BASE} and {r["S4_base"] for r in krows} == {S4_BASE}
    assert list(krows[0]) == BD.HEAD and BD.HEAD[:len(K.HEAD)] == K.HEAD
    main = krows[0]
    want = K.strat_values(bc, KR_SYN, "S3", "2022_2026")[0]
    for k in ("sharpe", "ret_k", "expo", "tpy_k", "dd", "dd_port", "wr_t"):
        assert float(main[f"S3_{k}"]) == pytest.approx(want[k], rel=1e-9, abs=1e-12) and main[f"S3_{k}"] != ""      # шесть показателей, dd_port, wr_t основы
    assert BD.backfill_bd(tmp_path / "vorota.csv", tmp_path / BD.NAME, tmp_path / "vorota", KR_SYN) == 0      # повтор ничего не дописывает
    assert BD.check_bd(tmp_path / "vorota.csv", tmp_path / BD.NAME, KR_SYN) == []


def test_event_points_save_credits_runb_gets_the_dividend_runa_never(tmp_path, monkeypatch):
    s3, s4 = "S3-H1-N50-MN-L-f0+runB", "S4-H4-p40-m3-L-f0+runA"
    row, d = open_pair(tmp_path, monkeypatch, s3, s4)
    zb, _ = R.load_series(d / f"{s3}.zach.parquet")
    za, _ = R.load_series(d / f"{s4}.zach.parquet")
    assert zb.G.sum() > 0 and (zb.G >= 0).all()                                                     # runB держит позицию через отсечку — дивиденд зачислен
    assert za.G.sum() == 0.0                                                                         # runA закрывается на закрытии последнего дня с дивидендом — зачислений нет
    assert (d / "S3-H1-N50-MN-L-f0.parquet").exists() and (d / "S4-H4-p40-m3-L-f0.parquet").exists()      # основы: точки круга 4–8 без дивидендов
    assert [r["S3_base"] for r in BD.read_bd(tmp_path / BD.NAME)] == ["S3-H1-N50-MN-L-f0"] * 3


def test_bd_check_catches_a_tampered_row(tmp_path, monkeypatch):
    open_pair(tmp_path, monkeypatch, S3_DV, S4_DVS)
    p = tmp_path / BD.NAME
    assert BD.check_bd(tmp_path / "vorota.csv", p, KR_SYN) == []
    rows = BD.read_bd(p)
    rows[1]["S4_ret_k"] = "7.5"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=BD.HEAD)
        w.writeheader()
        w.writerows(rows)
    bad = BD.check_bd(tmp_path / "vorota.csv", p, KR_SYN)
    assert len(bad) == 1 and "S4_ret_k" in bad[0] and "2022_2025" in bad[0]


def test_pair_without_dividend_points_writes_no_extra_files(tmp_path, monkeypatch):
    row, d = open_pair(tmp_path, monkeypatch, S3_PLAIN, S4_PLAIN)
    assert sorted(x.name for x in d.iterdir()) == sorted([f"{S3_PLAIN}.parquet", f"{S4_PLAIN}.parquet"]) and not (tmp_path / BD.NAME).exists()
    assert (tmp_path / "vorota_k.csv").exists() and BD.check_bd(tmp_path / "vorota.csv", tmp_path / BD.NAME, KR_SYN) == []


def test_pair_with_one_dividend_point_uses_the_other_point_itself_as_its_base(tmp_path, monkeypatch):
    open_pair(tmp_path, monkeypatch, S3_DV, S4_PLAIN)
    krows = BD.read_bd(tmp_path / BD.NAME)
    kk = K.read_csv_rows(tmp_path / K.NAME)
    assert {r["S4_base"] for r in krows} == {S4_PLAIN} and {r["S3_base"] for r in krows} == {S3_BASE}
    for a, b in zip(krows, kk):
        assert a["period"] == b["period"] and all(a[f"S4_{k}"] == b[f"S4_{k}"] for k in K.KEYS)    # у точки без дивидендов числа те же, что в `vorota_k.csv`


def test_base_series_takes_no_dividends_mutation_is_caught(tmp_path, monkeypatch):
    def check(root):
        d = root / "vorota" / "1"
        wc, _ = R.load_series(d / f"{S3_DV}.parquet")
        bc, _ = R.load_series(d / f"{S3_BASE}.parquet")
        assert (wc.G != bc.G).any()
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    open_pair(a, monkeypatch, S3_DV, S4_DVS)
    check(a)
    monkeypatch.setattr(BD, "base_wides", lambda bundle, pt: R9.wides9(bundle, pt))                  # мутация: «основа» считается с дивидендами
    open_pair(b, monkeypatch, S3_DV, S4_DVS)
    assert caught(check, b)


def test_svod_block_has_the_line_without_dividends_within_60_columns():
    def blk(v):
        r = {"num": "17", "n_ses": "1089", "years": "4.09"}
        r.update({f"{s}_{k}": v for s in K.STRATS for k in K.KEYS})
        r.update({"mera_pair_k": "1.871", "planka_k": "-1"})
        return r
    ks = {"2022_2026": blk("-100.123"), "2022_2025": blk("-100.123"), "2026": blk("-100.123")}
    plain = SK.open_block("17", ks, 1.871, -1)
    assert SK.open_block("17", ks, 1.871, -1, None) == plain                                         # без дивидендов блок прежний
    bd = {"2022_2026": {**blk("-100.123"), "S3_sharpe": "-0.346", "S3_ret_k": "2.87176470588", "S4_sharpe": "-0.169", "S4_ret_k": "2.53294117647"}}
    lines = SK.open_block("17", ks, 1.871, -1, bd)
    assert lines[:len(plain)] == plain and len(lines) == len(plain) + 2 and lines[len(plain)].startswith("без дивидендов:")
    assert "-0.346" in lines[-1] and "2.87" in lines[-1] and "-0.169" in lines[-1] and "2.53" in lines[-1] and max(len(x) for x in lines) <= SK.WIDTH
    big = {"2022_2026": blk("-100.123")}
    assert max(len(x) for x in SK.open_block("17", ks, 1.871, -1, big)) <= SK.WIDTH                  # крайние значения


def test_divpop_counts_changes_by_group_and_ignores_rounding_noise():
    import cel_divpop as DP
    from types import SimpleNamespace as NS
    pts = [NS(name="a", fam="CA", r9=""), NS(name="b", fam="CA", r9=""), NS(name="c", fam="CC", r9="runA")]
    zero = {m: 0.0 for m in DP.METRICS}
    d = {"a": dict(zero), "b": {**zero, "sharpe": 0.004, "ret_k": -0.2}, "c": {**zero, "mera_k": 1e-11}}                 # c: шум ниже 5e-10 — не изменение
    assert DP.changed(d) == ["b"]
    rows = {r[0]: r for r in DP.summarize(d, pts)}
    assert rows["CA"][1:3] == [2, 1]
    assert rows["CA"][3] == 0.004 and rows["CA"][4] == 0.2 and rows["runA"][2] == 0
    assert DP.group(pts[2]) == "runA" and DP.group(pts[0]) == "CA"


def test_check_kal_includes_the_bd_check(monkeypatch):
    monkeypatch.setattr(KC, "check_reestr_k", lambda df: [])
    monkeypatch.setattr(KC, "check_vorota_k", lambda *a, **k: [])
    monkeypatch.setattr(BD, "check_bd", lambda *a, **k: ["vorota_bd.csv: проба"])
    assert KC.check_kal(None, kr=KR_SYN) == ["vorota_bd.csv: проба"]
