"""Тесты ядра разбора потерь Г7п (Z18): известный ответ на синтетике, сумма вкладов = М17, мутация «доля по строкам»."""
import math

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import razbor_yadro as ya


def ql(r):
    return r - math.log(r) - 1.0


def lenta(r_po_bumagam: dict, datas: dict = None) -> pd.DataFrame:
    """Лента: f = 1, rv = r; r_po_bumagam {бумага: [r по датам]}; даты — подряд с 2019-01-02 (или `datas[бумага]`)."""
    rows = []
    d0 = pd.Timestamp("2019-01-02")
    for t, rs in r_po_bumagam.items():
        for i, r in enumerate(rs):
            dt = (datas or {}).get(t, [d0 + pd.Timedelta(days=j) for j in range(len(rs))])[i]
            rows.append({"ticker": t, "date": dt, "tp": dt + pd.Timedelta(days=1), "f": 1.0, "rv": float(r)})
    return pd.DataFrame(rows)


# A: 3 строки r = 1, 2, 0.5; B: 2 строки r = 4, 1 — разное число строк по бумагам (веса 1/6 и 1/4, не 1/5)
S1 = {"A": [1, 2, 0.5], "B": [4, 1]}
QA, QB = (ql(1) + ql(2) + ql(0.5)) / 3, (ql(4) + ql(1)) / 2
M_S1 = (QA + QB) / 2


def test_vesa_i_summa_vkladov_ravna_m17():
    d = ya.podgotovka(lenta(S1))
    assert ya.m17(d) == pytest.approx(M_S1, abs=1e-15)
    assert d["vklad"].sum() == pytest.approx(M_S1, abs=1e-12)
    assert d.loc[d.ticker == "A", "w"].iloc[0] == pytest.approx(1 / 6) and d.loc[d.ticker == "B", "w"].iloc[0] == pytest.approx(1 / 4)


def _summa_vkladov_ok(d) -> bool:
    return abs(d["vklad"].sum() - ya.m17(d)) < 1e-12


def test_mutaciya_dolya_po_strokam_lovitsya(monkeypatch):
    """Мутант: вес строки 1/N строк (доля потери по строкам), а не 1/(T·n бумаги). Сумма вкладов тогда ≠ М17, доля даты — другая."""
    ok = ya.podgotovka(lenta(S1))
    assert _summa_vkladov_ok(ok)
    dolya_ok = ya.koncentraciya(ok)[0]["dolya"]
    assert dolya_ok == pytest.approx((ql(4) / 4) / M_S1, abs=1e-12)  # дата 1: B (w = 1/4), A (r = 1) даёт 0

    def vesa_po_strokam(d):
        d = d.copy()
        d["n"] = d.groupby("ticker")["ticker"].transform("size")
        d["w"] = 1.0 / len(d)
        d["vklad"] = d["loss"] * d["w"]
        return d

    monkeypatch.setattr(ya, "vesa", vesa_po_strokam)
    mut = ya.podgotovka(lenta(S1))
    assert not _summa_vkladov_ok(mut)  # инвариант «сумма вкладов = М17» ловит мутанта
    assert abs(ya.koncentraciya(mut)[0]["dolya"] - dolya_ok) > 0.05  # и доля даты на мутанте другая (0.76 против 0.83)


def test_koncentraciya_izvestnyj_otvet():
    d = ya.podgotovka(lenta(S1))
    k = {r["kategoriya"]: r for r in ya.koncentraciya(d)}
    assert k["1 дат"]["dolya"] == pytest.approx((ql(4) / 4) / M_S1, abs=1e-12)
    assert k["1 дат"]["m17_bez"] == pytest.approx(((ql(2) + ql(0.5)) / 2 + 0.0) / 2, abs=1e-12)  # A: даты 2 и 3, B: дата 2 (r = 1, потеря 0)
    assert k["5 дат"]["dolya"] == pytest.approx(1.0, abs=1e-12)  # дат всего три
    assert math.isnan(k["5 дат"]["m17_bez"])  # без всех дат строк нет
    assert k["1% строк"]["n"] == 1 and k["1% строк"]["dolya"] == pytest.approx(k["1 дат"]["dolya"], abs=1e-12)  # одна строка — B дата 1


def test_po_datam_tp_chislo_bumag_i_r3():
    d = ya.podgotovka(lenta(S1))
    t = ya.po_datam(d)
    assert list(t.index)[0] == pd.Timestamp("2019-01-02") and t["n_bumag"].iloc[0] == 2 and t["n_r3"].iloc[0] == 1  # r = 4 > 3
    assert t["tp"].iloc[0] == pd.Timestamp("2019-01-03")
    assert t["vklad"].sum() == pytest.approx(M_S1, abs=1e-12)


def test_korziny_granicy_i_znak_zanizheniya():
    d = ya.podgotovka(lenta({"A": [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 0.9999999, 3.0]}))
    k = {r["korzina"]: r["n"] for r in ya.korziny(d)}
    # края корзин [a, b): 0.25 → «0.25-0.5», 0.5 → «0.5-1», 1.0 и 2.0 → «1-2» и «2-4», 4.0 → «>4»
    assert k == {"<0.25": 1, "0.25-0.5": 1, "0.5-1": 2, "1-2": 1, "2-4": 2, ">4": 1, "r>1 занижение": 3, "r<1 завышение": 4}


def test_zanizhenie_zavyshenie_doli_izvestnyj_otvet():
    d = ya.podgotovka(lenta(S1))
    k = {r["korzina"]: r for r in ya.korziny(d)}
    # занижение (rv > f): r = 2 (A, w = 1/6) и r = 4 (B, w = 1/4); завышение: r = 0.5 (A)
    assert k["r>1 занижение"]["dolya_m17"] == pytest.approx((ql(2) / 6 + ql(4) / 4) / M_S1, abs=1e-12)
    assert k["r<1 завышение"]["dolya_m17"] == pytest.approx((ql(0.5) / 6) / M_S1, abs=1e-12)
    assert k["r>1 занижение"]["dolya_m17"] + k["r<1 завышение"]["dolya_m17"] == pytest.approx(1.0, abs=1e-12)
    assert k["r>1 занижение"]["n"] == 2 and k["r<1 завышение"]["n"] == 1  # знак: rv > f — занижение


def test_obshchee_svoe_izvestnyj_otvet_na_tochnoj_strukture():
    """ln r = c_d ± 0.3 без шума: при известных дате и уровне бумаги потерь нет; границы б и а считаются в лоб."""
    c = [0.5, -0.2, 0.1, 0.0]
    d = ya.podgotovka(lenta({"A": [math.exp(x + 0.3) for x in c], "B": [math.exp(x - 0.3) for x in c]}))
    o = ya.obshchee_svoe(d)
    assert o["v_log"] == pytest.approx(0.0, abs=1e-12) and o["v_opt"] == pytest.approx(0.0, abs=1e-8)
    assert o["a_log"] == pytest.approx((ql(math.exp(0.3)) + ql(math.exp(-0.3))) / 2, abs=1e-12)
    cm = sum(c) / 4
    assert o["b_log"] == pytest.approx(sum(ql(math.exp(x - cm)) for x in c) / 4, abs=1e-12)
    K = [math.exp(x) for x in c]
    Km = sum(K) / 4
    assert o["b_opt"] == pytest.approx(sum(ql(k / Km) for k in K) / 4, abs=1e-12)  # оптимум QLIKE — среднее r, не среднее ln r
    La, Lb = math.exp(0.3), math.exp(-0.3)
    Lm = (La + Lb) / 2
    assert o["a_opt"] == pytest.approx((ql(La / Lm) + ql(Lb / Lm)) / 2, abs=1e-12)
    assert o["m17"] == pytest.approx(ya.m17(d), abs=1e-15)
    assert o["a_opt"] <= o["a_log"] + 1e-15 and o["b_opt"] <= o["m17"] and o["v_opt"] <= min(o["a_opt"], o["b_opt"]) + 1e-12


def test_uroven_log_mozhet_byt_vyshe_m17_a_opt_net():
    """Геометрический уровень не оптимален для QLIKE (тяжёлый хвост): б_log > М17, а б_opt ≤ М17 — граница именно оптимум."""
    d = ya.podgotovka(lenta({"A": [0.5] * 9 + [20.0], "B": [0.5] * 9 + [20.0]}))
    o = ya.obshchee_svoe(d)
    assert o["b_log"] > o["m17"] >= o["b_opt"]


def test_skachki_sobytie_i_odinochnye_i_granicy():
    base = [1.0, 1.0, 1.0]
    rs = {f"T{i}": list(base) for i in range(6)}
    for i in range(5):
        rs[f"T{i}"][0] = 5.0  # дата 1: пять бумаг r = 5 — общее событие
    rs["T0"][1] = 10.0  # дата 2: одна бумага — одиночный скачок
    rs["T5"][2] = 3.0  # ровно 3 — не скачок (строго > 3)
    d = ya.podgotovka(lenta(rs))
    s = ya.skachki(d)
    l5, l10 = ql(5), ql(10)
    assert (s["n_dat_sob"], s["n_skachki"], s["n_v_sob"], s["n_odin"]) == (1, 6, 5, 1)
    tot = 5 * l5 + l10 + ql(3)  # вес всех строк одинаков: 1/(6·3)
    assert s["dolya_v_sob"] == pytest.approx(5 * l5 / tot, abs=1e-12) and s["dolya_odin"] == pytest.approx(l10 / tot, abs=1e-12)
    assert s["dolya_skachki"] == pytest.approx((5 * l5 + l10) / tot, abs=1e-12)
    rs["T4"][0] = 1.0  # теперь на дате 1 четыре бумаги: не событие, четыре одиночных скачка
    s4 = ya.skachki(ya.podgotovka(lenta(rs)))
    assert (s4["n_dat_sob"], s4["n_v_sob"], s4["n_odin"]) == (0, 0, 5)


def _lenta_chastej():
    rs = {f"T{i}": [1.0, 1.0, 1.0] for i in range(6)}
    for i in range(5):
        rs[f"T{i}"][0] = 5.0
    rs["T0"][1] = 10.0
    return ya.podgotovka(lenta(rs))


def test_chasti_izvestnyj_otvet_i_summa_ravna_D():
    d = _lenta_chastej()
    m, l5, l10 = ya.m17(d), ql(5), ql(10)
    assert m == pytest.approx((5 * l5 + l10) / 18, abs=1e-12)
    r1, r2 = m - l10 / 12, l10 / 12  # без дат общих событий: у T0 строки r = 10 и 1 → q = l10/2; затем без одиночного — 0
    for cel, ожид in ((m - 0.5 * r1, (0.5 * r1, 0, 0, 0)), (m - r1 - 0.5 * r2, (r1, 0.5 * r2, 0, 0)), (-1.0, (r1, r2, 0, 1.0))):
        c = ya.chasti(d, cel)
        assert c["R1"] == pytest.approx(r1, abs=1e-12) and c["R2"] == pytest.approx(r2, abs=1e-12) and c["R3"] == pytest.approx(0, abs=1e-12)
        assert [c["p1"], c["p2"], c["p3"], c["p4"]] == pytest.approx(list(ожид), abs=1e-12)
        assert c["p1"] + c["p2"] + c["p3"] + c["p4"] == pytest.approx(c["D"], abs=1e-12)


def test_chasti_cel_vzyata_chasti_nol():
    d = _lenta_chastej()
    c = ya.chasti(d, ya.m17(d) + 0.01)
    assert c["D"] < 0 and (c["p1"], c["p2"], c["p3"], c["p4"]) == (0.0, 0.0, 0.0, 0.0)


def test_chasti_uroven_posle_udaleniya_znak_ne_pereputen():
    """Ряд с одним устойчивым смещением уровня бумаги (r = 2 всегда у A, r = 0.5 у B), без скачков: (iii) даёт снижение > 0."""
    d = ya.podgotovka(lenta({"A": [2.0] * 8, "B": [0.5] * 8}))
    c = ya.chasti(d, 0.0)
    assert c["R1"] == 0 and c["R2"] == 0 and c["R3"] == pytest.approx(ya.m17(d), abs=1e-12) and c["M3"] == pytest.approx(0, abs=1e-12)
    assert c["p3"] == pytest.approx(c["R3"], abs=1e-12) and c["p4"] == pytest.approx(0, abs=1e-12)


def test_po_bumagam_i_godam_summa_ravna_D():
    d = ya.podgotovka(lenta(S1, {"A": [pd.Timestamp("2018-12-28"), pd.Timestamp("2019-01-02"), pd.Timestamp("2019-01-03")],
                                  "B": [pd.Timestamp("2018-12-28"), pd.Timestamp("2019-01-02")]}))
    cel = 0.3
    b = ya.po_bumagam(d, cel).set_index("ticker")
    assert b.loc["A", "izb"] == pytest.approx((QA - cel) / 2, abs=1e-12) and b.loc["B", "izb"] == pytest.approx((QB - cel) / 2, abs=1e-12)
    assert b["izb"].sum() == pytest.approx(M_S1 - cel, abs=1e-12) and b["dolya_D"].sum() == pytest.approx(1.0, abs=1e-12)
    g = ya.po_godam(d, cel).set_index("god")
    assert g.loc[2018, "ves"] == pytest.approx(1 / 6 + 1 / 4, abs=1e-12) and g.loc[2018, "vklad"] == pytest.approx(ql(4) / 4, abs=1e-12)
    assert g.loc[2018, "izb"] == pytest.approx(ql(4) / 4 - cel * (1 / 6 + 1 / 4), abs=1e-12)
    assert g["izb"].sum() == pytest.approx(M_S1 - cel, abs=1e-12) and g["ves"].sum() == pytest.approx(1.0, abs=1e-12)


def test_dolya_D_ne_opredelena_pri_vzyatoj_celi():
    d = ya.podgotovka(lenta(S1))
    assert ya.po_bumagam(d, 1.0)["dolya_D"].isna().all() and ya.po_godam(d, 1.0)["dolya_D"].isna().all()


def test_effekt_flaga_izvestnyj_otvet():
    d = ya.podgotovka(lenta(S1))
    e = ya.effekt_flaga(d, (d["ticker"] == "B").to_numpy())
    assert e["n"] == 2 and e["dolya_strok"] == pytest.approx(0.4)
    assert e["sred_s"] == pytest.approx(QB * 1.0, abs=1e-12) and e["sred_bez"] == pytest.approx(QA, abs=1e-12)  # B: 2 строки, A: 3 строки, среднее по строкам
    assert e["dolya_m17"] == pytest.approx((QB / 2) / M_S1, abs=1e-12)  # вклад B = q_B / T
    assert e["izb"] == pytest.approx(M_S1 - QA, abs=1e-12)  # М17 без строк B = q_A
    e0 = ya.effekt_flaga(d, np.zeros(len(d), dtype=bool))
    assert e0["n"] == 0 and math.isnan(e0["sred_s"]) and e0["dolya_m17"] == 0.0
    assert math.isnan(ya.effekt_flaga(d, np.ones(len(d), dtype=bool))["izb"])


def test_pustaya_lenta_nulevoj_rv_i_nekorrektnyj_f():
    pust = lenta(S1).iloc[0:0]
    with pytest.raises(ValueError, match="пустая лента"):
        ya.podgotovka(pust)
    nol = lenta(S1)
    nol["rv"] = 0.0
    with pytest.raises(ValueError, match="rv > 0"):
        ya.podgotovka(nol)
    chast = lenta(S1)
    chast.loc[0, "rv"] = 0.0  # строка rv = 0 исключается, остальные считаются
    assert len(ya.podgotovka(chast)) == len(chast) - 1
    for bad in (0.0, -1.0, float("nan")):
        x = lenta(S1)
        x.loc[1, "f"] = bad
        with pytest.raises(ValueError, match="f"):
            ya.podgotovka(x)
    with pytest.raises(ValueError, match="нет столбцов"):
        ya.podgotovka(lenta(S1).drop(columns=["tp"]))


def test_odna_bumaga_i_deleniye_na_nol_ne_ronyayut():
    d = ya.podgotovka(lenta({"A": [1.0, 2.0, 3.0]}))
    assert ya.m17(d) == pytest.approx((ql(2) + ql(3)) / 3, abs=1e-12) and d["vklad"].sum() == pytest.approx(ya.m17(d), abs=1e-12)
    assert ya.skachki(d)["n_skachki"] == 0  # r = 3 не скачок
    assert ya.chasti(d, 0.0)["p4"] >= 0
