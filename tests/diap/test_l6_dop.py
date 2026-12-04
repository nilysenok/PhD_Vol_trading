"""L12a: выходные в годах, «лет» и сделок в год при двух делителях, вход в последний день, бумага без позиций (делитель 17 → 16),
малое число дней в позиции, хвост 2026 (даты ряда, не календарные), ключевая ставка рядом с рядом печати. Известные ответы — руками."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import l6_a_tablicy as A  # noqa: E402
import l6_dop as D  # noqa: E402
import l6_raschet as R  # noqa: E402
import l6_sverka as S  # noqa: E402
import l6_stavka as V  # noqa: E402
import l6_tabl as T  # noqa: E402

Y = R.Y
RF = pd.Series(0.365, index=pd.date_range("2023-11-01", "2026-03-31"))  # 36,5 % годовых: 0,001 в день


def mk(pos, tk, start="2024-01-01", ret=0.01, bd=False):
    """Бумага с позициями pos по календарным датам подряд (с выходными; bd — только будни); доходность pos·ret."""
    pos = np.asarray(pos, float)
    return pd.DataFrame({"date": (pd.bdate_range if bd else pd.date_range)(start, periods=len(pos)), "ticker": tk, "position": pos,
                         "daily_gross_return": pos * ret})


# ── выходные ───────────────────────────────────────────────────────────────────────────────────────────
def test_l6_po_godam_dat_v_vyhodnye_izvestnyj_otvet():
    """30.12.2023 (сб), 31.12 (вс) — 2023; 01.01.2024 (пн) … 14.01 (вс): суббот и воскресений 6, 7, 13, 14 января = 4."""
    d = mk(np.tile([1.0, 0.0], 8), "AAA", start="2023-12-30")  # 16 дат подряд: 30.12.2023 … 14.01.2024
    r = {x["god"]: x for x in R.po_godam("S5", d, RF, years=[2023, 2024])}
    assert (r[2023]["dnej"], r[2023]["dat_v_vyhodnye"]) == (2, 2)
    assert (r[2024]["dnej"], r[2024]["dat_v_vyhodnye"]) == (14, 4)


def test_l6_stroki_perioda_izvestnyj_otvet_i_vhod_v_poslednij_den():
    """AAA: вход из нуля на 3-й день, 8 дат с 01.01.2024 (пн) по 08.01 — суббота 6.01 и воскресенье 7.01 в периоде; BBB: вход на последней дате."""
    a = mk([0, 0, 1, 1, 0, 0, 0, 0], "AAA", ret=0.01)
    b = mk([0, 0, 0, 0, 0, 0, 0, 1], "BBB", ret=0.01)
    d = pd.concat([a, b], ignore_index=True)
    res = {p: {st: (None, R.metriki_bumagi(d, RF), None)} for p in ("P1", "P2") for st in ("S5",)}
    dd = {p: {"S5": d} for p in ("P1", "P2")}
    rows = pd.DataFrame(D.stroki_perioda({p: {"S5": d, "S6": d} for p in ("P1", "P2")}, {p: {"S5": res[p]["S5"], "S6": res[p]["S5"]} for p in res}))
    g = lambda tip: rows[(rows.tip == tip) & (rows.period == "P2") & (rows.strategiya == "S5")].iloc[0]  # noqa: E731
    assert g("chislo_dat_perioda")["chislo"] == 8 and g("dat_v_vyhodnye")["chislo"] == 2
    assert g("let_po_delitelyu_generatora")["chislo"] == pytest.approx(8 / 252)
    assert g("let_kalendarnyh")["chislo"] == pytest.approx(8 / 365.25)  # 01.01–08.01.2024 включительно: 8 календарных дней
    # входы из нуля: AAA — 1, BBB — 1 → среднее по двум бумагам 1; по делителю генератора: 1 / (8/252) = 31,5
    assert g("sdelok_v_god_delitel_generatora")["chislo"] == pytest.approx(31.5)
    assert g("sdelok_v_god_kalendarnyj_delitel")["chislo"] == pytest.approx(1 / (8 / 365.25))
    assert g("vhodov_v_poslednij_den")["chislo"] == 1 and "BBB" in g("vhodov_v_poslednij_den")["primechanie"]
    assert "комиссия списана, результата ещё нет" in g("vhodov_v_poslednij_den")["primechanie"]
    assert set(rows.tip) == {"chislo_dat_perioda", "dat_v_vyhodnye", "let_po_delitelyu_generatora", "let_kalendarnyh",
                             "sdelok_v_god_delitel_generatora", "sdelok_v_god_kalendarnyj_delitel", "vhodov_v_poslednij_den"}
    assert len(rows) == 28 and dd


def test_l6_vhod_v_poslednij_den_tolko_iz_nulya():
    """A: вход из нуля на последней дате — считается; B: уже в позиции — нет; C: закрыл — нет; D: плоская — нет; E: разворот − → + (из ненуля) — нет."""
    n = 5
    d = pd.concat([mk([0, 0, 0, 0, 1], "A"), mk([1] * n, "B"), mk([1, 1, 1, 1, 0], "C"), mk([0] * n, "D"), mk([-1, -1, -1, -1, 1], "E")],
                  ignore_index=True)
    assert D.vhody_v_poslednij_den(d) == ["A"]
    assert D.vhody_v_poslednij_den(d[d["date"] < d["date"].max()]) == []  # без последнего дня входа нет (последний день сдвинулся)


# ── бумага без позиций: изменение только от делителя ──────────────────────────────────────────────────────
def _tri():
    """Будни (разрыв пятница → понедельник даёт cal_days = 3: без него Шарп не зависит от масштаба и проверка вырождается)."""
    return pd.concat([mk([0, 1, 1, 0, -1, -1, 0, 1, 0, 0], "AAA", ret=0.01, bd=True),
                      mk([1, 1, 0, 0, -1, 0, 1, 1, 0, 0], "BBB", ret=-0.004, bd=True), mk(np.zeros(10), "CCC", bd=True)], ignore_index=True)


def test_l6_bumaga_bez_pozicij_sharpe_ravno_baza_x_17_na_16():
    d = _tri()
    base = Y.metrics(R.portfel_ravnye(d, RF))["sharpe"]
    bez = R.bez_bumagi(d, RF, "CCC")["sharpe"]  # независимый путь: портфель из двух бумаг, делитель 2
    prim, chislo = D.primechanie_bez_pozicij(d, RF, "CCC")
    assert bez == pytest.approx(chislo, abs=1e-12) and bez != pytest.approx(base, abs=1e-4)  # делитель действительно меняет число
    assert prim.startswith("бумага без позиций: изменение Шарпа — только от делителя 2 вместо 3") and f"{chislo:.6f}" in prim
    # у бумаги с позициями то же умножение даёт другое число: проверка не тривиальна
    assert D.primechanie_bez_pozicij(d, RF, "AAA") == ("", pytest.approx(float("nan"), nan_ok=True))
    assert abs(R.bez_bumagi(d, RF, "AAA")["sharpe"] - chislo) > 1e-3


def test_l6_spravochnye_stroka_bez_bumagi_bez_pozicij_pomechena():
    d = _tri()
    dd = {p: {"S5": d, "S6": d} for p in ("P1", "P2")}
    sp = S.spravochnye(dd, RF, RF)
    s = sp[(sp.tip == "bez_bumagi") & (sp.period == "P1") & (sp.strategiya == "S5") & (sp.skhema == S.EW)].set_index("isklyucheno")
    assert s.loc["CCC", "primechanie"].startswith("бумага без позиций") and s.loc["CCC", "chislo"] == pytest.approx(s.loc["CCC", "sharpe_stavka"], abs=1e-12)
    assert s.loc["AAA", "primechanie"] == "" and np.isnan(s.loc["AAA", "chislo"])
    assert S.sverit_delitel(sp) == []
    bad = sp.copy()
    bad.loc[(bad.isklyucheno == "CCC") & (bad.skhema == S.EW), "chislo"] += 1e-4  # подложенная ошибка: число делителя не то
    assert len(S.sverit_delitel(bad)) == 4  # 2 периода × 2 стратегии


# ── малое число дней в позиции ───────────────────────────────────────────────────────────────────────
def test_l6_po_tikeram_pometka_menshe_10_dnej():
    d = pd.concat([mk(np.ones(9), "N09"), mk(np.ones(10), "N10"), mk(np.ones(1), "N01"), mk(np.zeros(12), "N00")], ignore_index=True)
    t = R.metriki_bumagi(d, RF)
    par = pd.DataFrame([{"strategiya": "S5", "bumaga": tk, "god_testa": 2024, "chislo_konfiguracij": 10, "sig_filter_set": 3.0,
                         "rm_rm_type": "atr", "rm_max_hold": 5.0, "rm_tp_mult": 0.3, "rm_sl_mult": 0.75, "sig_pivot_period": "monthly",
                         "sig_pivot_type": "classic", "rm_tp_target": np.nan, "rm_sl_target": np.nan, "sig_vwap_window": np.nan,
                         "sig_dev_mult": np.nan, "sig_dir_bias": np.nan, "rm_sl_dev": np.nan} for tk in ("N09", "N10", "N01", "N00")])
    par = pd.concat([par, par.assign(strategiya="S6")], ignore_index=True)
    out = T.po_tikeram({"S5": (None, t, None), "S6": (None, t, None)}, "P1", par)
    p = out[out.strategiya == "S5"].set_index("bumaga")
    malo = "меньше 10 дней в позиции: Шарп бумаги не показателен"  # текст из задания, не из кода
    assert T.MALO_DNEJ == 10 and T.POMETKA_MALO == malo
    assert (p.loc["N09", "pometka"], p.loc["N01", "pometka"]) == (malo, malo)  # 9 и 1 день — помечены
    assert p.loc["N10", "pometka"] == "" and p.loc["N00", "pometka"] == "нет позиций"  # ровно 10 — нет; 0 — своя пометка
    assert np.isfinite(p.loc["N01", "sharpe_torgovyj"])  # значение остаётся: меняется только пометка


# ── хвост 2026 и ключевая ставка ────────────────────────────────────────────────────────────────────────
def _stavka_hvosta():
    """Календарный ряд: 21 % до 30.12.2025 (ряд печати), 16 % с 31.12.2025 (календарь)."""
    return pd.concat([pd.Series(0.21, index=pd.date_range("2025-12-20", "2025-12-30")),
                      pd.Series(0.16, index=pd.date_range("2025-12-31", "2026-02-03"))])


def test_l6_tablica_stavki_hvost_dati_ryada_a_ne_kalendarnye_dni():
    dni = pd.DatetimeIndex(["2025-12-29", "2025-12-30", "2026-01-05", "2026-01-06"])  # 31.12–04.01 — не даты ряда
    kl = pd.Series(16.0, index=pd.date_range("2025-12-22", "2026-02-03"))
    t = V.tablica_stavki(_stavka_hvosta(), None, pd.Timestamp("2025-12-30"), dni=dni, kl=kl)
    assert t[["data_nachala", "data_konca", "chislo_dat"]].values.tolist() == [["2025-12-29", "2025-12-30", 2], ["2026-01-05", "2026-01-06", 2]]
    assert V.tablica_stavki(_stavka_hvosta(), None, pd.Timestamp("2025-12-30"), kl=kl).iloc[-1]["chislo_dat"] == 35  # без dni — календарные
    assert t.iloc[-1]["ryad_raven_klyuchevoj"] == "да" and t.iloc[-1]["klyuchevaya_stavka_po_datam_vstupleniya"] == "16.00 % (с 22.12.2025)"
    assert t.iloc[0]["ryad_raven_klyuchevoj"] == "нет" and "до 5.00 п. п." in t.iloc[0]["klyuchevaya_pometka"]  # ряд 21 %, ключевая 16 %


def test_l6_klyuchevaya_otrezka_net_istochnika_chastichno_i_stupeni():
    kl = pd.concat([pd.Series(21.0, index=pd.date_range("2024-10-28", "2025-06-08")), pd.Series(20.0, index=pd.date_range("2025-06-09", "2025-07-27"))])
    do = V.klyuchevaya_otrezka(pd.DatetimeIndex(["2022-03-01", "2022-03-02"]), 20.0, kl)
    assert do == ("", "", V.NET_ISTOCHNIKA)  # нет источника: пусто с пометкой, не «нет»
    st = V.klyuchevaya_otrezka(pd.DatetimeIndex(["2025-06-06", "2025-06-09", "2025-06-10"]), 21.0, kl)
    assert st[0] == "21.00 % (с 28.10.2024); 20.00 % (с 09.06.2025)" and st[1] == "нет" and "до 1.00 п. п." in st[2]
    ok = V.klyuchevaya_otrezka(pd.DatetimeIndex(["2025-01-10", "2025-01-13"]), 21.0, kl)
    assert ok == ("21.00 % (с 28.10.2024)", "да", "")
    ch = V.klyuchevaya_otrezka(pd.DatetimeIndex(["2024-10-25", "2024-10-28"]), 21.0, kl)  # граница начала источника
    assert ch[1] == "да" and V.NET_ISTOCHNIKA in ch[2] and "28.10.2024" in ch[2]


def test_l6_sverit_hvost_lovit_kalendarnye_dni_i_nachalo_31_12(monkeypatch):
    monkeypatch.setattr(A, "HVOST_DAT", 2)
    d = mk([1.0] * 4, "AAA", start="2025-12-29").assign(date=pd.to_datetime(["2025-12-29", "2025-12-30", "2026-01-05", "2026-01-06"]))
    dd = {"P2": {"S5": d, "S6": d}}
    ok = pd.DataFrame({"data_nachala": ["2025-12-29", "2026-01-05"], "chislo_dat": [2, 2]})
    assert A.sverit_hvost(dd, ok) == []
    assert A.sverit_hvost(dd, ok.assign(chislo_dat=[2, 36]))  # календарные дни вместо дат ряда
    assert A.sverit_hvost(dd, ok.assign(data_nachala=["2025-12-29", "2025-12-31"]))  # начало хвоста 31.12 вместо 05.01
