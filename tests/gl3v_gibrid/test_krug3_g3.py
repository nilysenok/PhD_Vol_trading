"""Лист Г круга 3 (Z06, К05): слои Д, Э, В и цепочка Г3 — известные ответы, перебор, утечка (синтетика и настоящие ряды), мутации, плохие входы, свод реестров."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug3_g3 as K, krug3_g3_tabl as T, metr, pravila_p as PP, pravila_v as V, smes as S, svod_reestrov as SV

D0 = pd.Timestamp("2019-01-01")


def utechka_vyhod(monkeypatch):
    """Мутация «в оценку попала строка с tp > d»: известно всё, что наступит в ближайшие 30 дней."""
    monkeypatch.setattr(S, "chislo_izvestnyh", lambda tp, d: np.searchsorted(tp, np.asarray(d) + np.timedelta64(30, "D"), side="right"))


def sint(n=300, seed=0):
    """17 бумаг × n дней; пул `sostav(1)` из 10 рядов ≈ 1e-4·шум; цель на следующий торговый день; гэп каждые 40 дней (g² = 3e-5), выходные ячейки (1,0), (0,1), (1,1)."""
    rng = np.random.default_rng(seed)
    cal, cols = pd.bdate_range("2019-01-01", periods=n + 1), PP.sostav(1)
    rows = []
    for i in range(17):
        for k in range(n):
            gap = float(k % 40 == 7)
            r = dict(ticker=f"T{i:02d}", date=cal[k], tp=cal[k + 1], rv=1e-4 * float(np.exp(rng.normal(0, 0.3))) * (0.4 if k % 25 in (2, 3, 10) else 1.0),
                     div_s_gap_tp=gap, div_s_g2=3e-5 * gap, vyh_d=float(k % 25 in (3, 10)), vyh_tp=float(k % 25 in (2, 10)))
            r |= dict(zip(cols, 1e-4 * np.exp(rng.normal(0, 0.1, len(cols)))))
            rows.append(r)
    return pd.DataFrame(rows).sort_values(["ticker", "date"]).reset_index(drop=True), cols


@lru_cache(maxsize=None)
def sint_k():
    df, cols = sint()
    return df, cols, K.schitat_ryady(df, cols)


@lru_cache(maxsize=None)
def gor(h: int):
    return K.schitat_gorizont(h)


# ---- слой В: известный ответ, перебор ---------------------------------------------------------------------------------------------------------
def stroki_v(spec):
    """spec — (бумага, день_даты, день_цели, rv, f, ячейка) → массивы входа слоя В."""
    ti, d, tp, rv, f, y = (np.array(x) for x in zip(*spec))
    return ti.astype(int), D0 + pd.to_timedelta(d, "D"), D0 + pd.to_timedelta(tp, "D"), rv.astype(float), f.astype(float), y.astype(int)


def test_v_izvestnyj_otvet_ves_po_bumagam_i_styagivanie():
    """Ячейка 1: бумага 0 — 10 строк rv/f = 2, бумага 1 — одна строка rv/f = 4; на дату 100 известны все: среднее по бумагам (2 + 4)/2 = 3, не по строкам (24/11)."""
    spec = [(0, k, k + 1, 2.0, 1.0, 1) for k in range(10)] + [(1, 5, 6, 4.0, 1.0, 1)] + [(0, 100, 101, 7.0, 1.0, 1)]
    m, n = V.mnozhiteli(*stroki_v(spec))
    assert n[-1] == 11 and m[-1] == pytest.approx(1 + 11 / 41 * (3.0 - 1.0), rel=1e-14)
    assert abs(m[-1] - (1 + 11 / 41 * (24 / 11 - 1))) > 1e-3  # мутация «среднее по строкам» даёт другое число


def test_v_yachejka_00_i_nepustye_bez_istorii_ne_menyayutsya():
    spec = [(0, 0, 1, 5.0, 1.0, 0), (0, 3, 4, 5.0, 1.0, 0), (0, 10, 11, 5.0, 1.0, 2), (0, 11, 12, 5.0, 1.0, 2)]
    m, n = V.mnozhiteli(*stroki_v(spec))
    assert m[0] == 1.0 and m[1] == 1.0 and n[0] == 0  # ячейка (0,0) не меняется
    assert m[2] == 1.0 and n[2] == 0  # в ячейке 2 нет известных строк на дату 10 (цель первой — день 11)
    assert n[3] == 1  # на дату 11 известна строка с tp = 11 and m[3] == pytest.approx(1 + 1 / 31 * (5.0 - 1.0), rel=1e-14)


def test_v_tolko_tp_ne_bolshe_d_i_mutaciya(monkeypatch):
    spec = [(0, 0, 20, 9.0, 1.0, 1), (0, 5, 6, 1.0, 1.0, 1)]  # строка с датой 0 цель имеет на дне 20; на дату 5 она не известна
    m, n = V.mnozhiteli(*stroki_v(spec))
    assert n[1] == 0 and m[1] == 1.0
    utechka_vyhod(monkeypatch)
    m2, n2 = V.mnozhiteli(*stroki_v(spec))
    assert n2[1] > n[1] and m2[1] > 1.2  # мутация «tp > d в окне» видна


def test_v_perebor_minimum_vzveshennogo_qlike_bez_styagivaniya():
    """Честная половина: множитель при k = 0 — минимум взвешенного QLIKE: перебор 4000 значений не лучше найденного."""
    rng = np.random.default_rng(1)
    spec = [(int(rng.integers(0, 4)), k, k + 1, float(np.exp(rng.normal(0, 0.7))), 1.0, 3) for k in range(60)] + [(0, 200, 201, 1.0, 1.0, 3)]
    ti, d, tp, rv, f, y = stroki_v(spec)
    m, _ = V.mnozhiteli(ti, d, tp, rv, f, y, k=1e-12)
    z, ak = ti[:-1], rv[:-1] / f[:-1]
    om = 1.0 / (len(set(z)) * np.array([(z == t).sum() for t in z]))  # вес строки 1/(P·n бумаги)
    obj = lambda c: float((om * (ak / c + np.log(c))).sum())  # noqa: E731
    grid = np.exp(np.linspace(-3, 3, 4000))
    assert obj(m[-1]) <= min(obj(c) for c in grid) + 1e-12
    assert m[-1] == pytest.approx(float((om * ak).sum() / om.sum()), rel=1e-9)  # и сам множитель — взвешенное среднее rv/f


def test_v_znak_i_mutaciya_f_na_rv():
    """rv > f → множитель > 1 (недопрогноз растёт), rv < f → < 1; перепутанное отношение f/rv дало бы обратное."""
    up = V.mnozhiteli(*stroki_v([(0, 0, 1, 3.0, 1.0, 1), (0, 9, 10, 1.0, 1.0, 1)]))[0][-1]
    dn = V.mnozhiteli(*stroki_v([(0, 0, 1, 1.0, 3.0, 1), (0, 9, 10, 1.0, 1.0, 1)]))[0][-1]
    assert up > 1.0 > dn


def test_v_plohie_vhody_otkaz():
    base = stroki_v([(0, 0, 1, 2.0, 1.0, 1), (0, 5, 6, 2.0, 1.0, 1)])
    for i, bad in ((3, 0.0), (3, -1.0), (3, np.nan), (4, 0.0), (4, np.nan)):
        x = list(base)
        x[i] = x[i].copy()
        x[i][0] = bad
        with pytest.raises(ValueError):
            V.mnozhiteli(*x)
    with pytest.raises(ValueError):
        V.nomer_yacheyki([0, 2], [0, 0])
    with pytest.raises(ValueError):
        V.nomer_yacheyki([np.nan], [0])
    e = V.mnozhiteli(*(x[:0] for x in base))
    assert len(e[0]) == 0  # пустая лента — пустой ответ, не падение


def test_v_dyra_v_ryade_bumagi_i_nomer_yachejki():
    assert V.nomer_yacheyki([1, 0, 1, 0], [0, 1, 1, 0]).tolist() == [1, 2, 3, 0]
    spec = [(0, 0, 1, 2.0, 1.0, 1), (0, 1, 2, 2.0, 1.0, 1), (1, 40, 41, 2.0, 1.0, 1), (0, 50, 51, 1.0, 1.0, 1)]  # у бумаги 1 нет прошлых строк до даты 40: дыра
    m, n = V.mnozhiteli(*stroki_v(spec))
    assert n[-1] == 3 and m[-1] == pytest.approx(1 + 3 / 33 * (2.0 - 1.0), rel=1e-14)


# ---- ансамбль Э и слой Д ----------------------------------------------------------------------------------------------------------------------
def test_ansambl_geometricheskoe_i_otkaz():
    assert V.ansambl([[1.0, 4.0, 2.0]]).tolist() == pytest.approx([2.0], rel=1e-14)
    assert V.ansambl(np.full((3, 8), 3e-4)).tolist() == pytest.approx([3e-4] * 3, rel=1e-14)
    assert V.ansambl([[1.0, 100.0]])[0] < 50.5  # не арифметическое
    for bad in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            V.ansambl([[1.0, bad]])


def test_sloj_d_tolko_gep_v_urovnyah_i_otkaz():
    F = np.array([[1e-4, 2e-4], [1e-4, 2e-4]])
    out = V.sloj_d(F, [1, 0], [4e-4, 4e-4])
    np.testing.assert_allclose(out, [[5e-4, 6e-4], [1e-4, 2e-4]], rtol=1e-14)
    assert abs(np.exp(np.log(1e-4) + 4e-4) - 5e-4) > 1e-4  # мутация «g² к ln F» даёт другое число
    assert V.sloj_d(F, [0, 0], [4e-4, 4e-4]).tolist() == F.tolist()  # h22: строк гэпа нет — слой пуст
    for g2 in (-1e-4, np.nan):
        with pytest.raises(ValueError):
            V.sloj_d(F, [1, 0], [g2, 0.0])


# ---- цепочка: известные ответы на синтетике ---------------------------------------------------------------------------------------------------
def test_cepochka_gep_vse_ryady_poluchayut_g2():
    df, cols, (out, Fr, vm) = sint_k()
    gap = df["div_s_gap_tp"].to_numpy() == 1
    assert gap.any()
    for k, k0 in (("A2_D", "A2"), ("P1_D", "P1")):  # равные веса: вне гэпа сырой и исправленный ряд совпадают (у P2, P4 веса зависят от исправленной истории)
        i0 = PP.IMENA.index(k0)
        assert (out[k][~gap] == Fr[~gap, i0]).all() and (out[k][gap] > Fr[gap, i0]).all()
    assert (out["G3_bez_V"][gap] > out["E_bez_D"][gap]).all()
    assert np.allclose(out["D_posle_smesi"][gap], out["E_bez_D"][gap] + 3e-5, rtol=1e-12) and (out["D_posle_smesi"][~gap] == out["E_bez_D"][~gap]).all()
    assert Fr.shape[1] == 8
    np.testing.assert_allclose(out["E_bez_D"], np.exp(np.log(Fr).mean(axis=1)), rtol=1e-14)  # Э — геометрическое среднее восьми правил, не арифметическое


def test_cepochka_g3_ravno_e_na_yachejke_00_i_dobavlyaet_mnozhitel():
    df, cols, (out, Fr, vm) = sint_k()
    y0 = vm["yach"] == 0
    assert (out["G3"][y0] == out["G3_bez_V"][y0]).all() and (vm["m"][y0] == 1.0).all()
    assert np.allclose(out["G3"], out["G3_bez_V"] * vm["m"], rtol=1e-14)
    i = np.flatnonzero((vm["yach"] > 0) & (vm["n"] > 50))
    assert len(i) > 0 and (vm["m"][i] < 1.0).all()  # на синтетике в ячейках rv в 0,4 раза ниже прогноза: множитель < 1


def test_cepochka_tochnyj_prognoz_ravnye_ryady_dayut_nol_poter():
    df, cols = sint(n=200)
    for c in cols:
        df[c] = df["rv"]  # каждый ряд пула точен
    df[["div_s_gap_tp", "div_s_g2"]] = 0.0
    df[["vyh_d", "vyh_tp"]] = 0.0
    out, Fr, vm = K.schitat_ryady(df, cols)
    for k in ("G3", "A2_D", "P2_Wexp_ur_D", "E_bez_D"):
        assert np.allclose(out[k], df["rv"].to_numpy(), rtol=1e-9)
    assert (vm["m"] == 1.0).all()


# ---- утечка: синтетика и настоящие ряды ------------------------------------------------------------------------------------------------------
def test_utechka_sintetika_net_i_mutaciya_lovitsya(monkeypatch):
    df, cols = sint()
    daty = [df["date"].unique()[202], df["date"].unique()[253]]  # дни 202 и 253 — строки в ячейках слоя В (k % 25 = 2, 3), цель d + 1
    assert K.utechka(df, cols, daty) == 0.0
    utechka_vyhod(monkeypatch)
    assert K.utechka(df, cols, daty) > 1e-9


def test_utechka_nastoyashchie_ryady_dve_daty_cepochka_i_sloj_v(monkeypatch):
    u = K.utechka_real()
    assert u["cepochka"] == 0.0 and u["sloj_v"] == 0.0
    utechka_vyhod(monkeypatch)
    full = pd.read_parquet(K.PANEL_R / "PANEL_R_full_h1.parquet")
    base = full[full["v_m17"]][["ticker", "date", "tp", "rv", "vyh_d", "vyh_tp", *PP.BAZA]]
    assert K.utechka_v(base, K.TOCHKI_V) > 1e-6  # мутация «tp > d» видна на строках выходных сессий 2025 года


def test_utechka_v_dejstvitelno_proveryaet_stroki_vyhodnyh():
    full = pd.read_parquet(K.PANEL_R / "PANEL_R_full_h1.parquet")
    P = full[full["v_m17"] & (full["date"] <= K.TOCHKI_V[0])]
    assert ((P["vyh_d"] == 1) | (P["vyh_tp"] == 1)).sum() > 100  # до даты проверки в ячейках есть строки — проверка не пустая


# ---- правило известности и данные ----------------------------------------------------------------------------------------------------------
def test_dannye_dividend_tolko_strogoe_pravilo():
    full = pd.read_parquet(K.PANEL_R / "PANEL_R_full_h5.parquet")
    df, cols = K.dannye(5, full, None, "full")
    P = full[full["v_m17"]].sort_values(["ticker", "date"]).reset_index(drop=True)
    assert (df["div_s_gap_tp"].to_numpy() == P["div_s_gap_tp"].to_numpy()).all() and (df["div_s_g2"].to_numpy() == P["div_s_g2"].to_numpy()).all()
    assert (P["div_m_gap_tp"] != P["div_s_gap_tp"]).any()  # на h5 правила различаются — подмена на div_m_* была бы заметна
    assert len(cols) == len(PP.sostav(5))


def test_dannye_t2019_istoriya_iz_full_i_2019_iz_t2019():
    full, t19 = (pd.read_parquet(K.PANEL_R / f"PANEL_R_{p}_h5.parquet") for p in ("full", "T2019"))
    df, cols = K.dannye(5, full, t19, "T2019")
    assert df["date"].dt.year.min() == 2017 and df["date"].dt.year.max() == 2019 and set(PP.BAZA) <= set(cols)


def test_plohie_vhody_pustaya_lenta_i_nol_rv():
    df, cols = sint(n=30)
    with pytest.raises(ValueError):
        K.schitat_ryady(df.iloc[:0], cols)
    d2 = df.copy()
    d2.loc[5, "rv"] = 0.0
    with pytest.raises(ValueError):
        K.schitat_ryady(d2, cols)
    d3 = df.copy()
    d3.loc[5, "div_s_g2"] = -1e-5
    d3.loc[5, "div_s_gap_tp"] = 1.0
    with pytest.raises(ValueError):
        K.schitat_ryady(d3, cols)


# ---- настоящие ряды: равенство прежним кругам и свойства слоёв ---------------------------------------------------------------------------
def test_osnova_komponenty_d1_i_pul_ravny_prezhnim_krugam():
    for h in (1, 5):
        s = K.sverki([gor(h)])
        assert max(s.values()) < 1e-9, s


def test_realnye_svojstva_sloev_h1():
    r = gor(1)
    rez = pd.DataFrame(r["rez"]).set_index(["pravilo", "period"])["m17"]
    assert rez[("G3", "T2019")] == rez[("G3_bez_V", "T2019")]  # в 2019 году сессий выходного дня нет: слой В пуст
    assert rez[("G3", "full")] < rez[("G3_bez_V", "full")] < rez[("A2_D", "full")] + 0.02
    assert rez[("A2_D", "full")] < rez[("A2", "full")]  # слой Д помогает на h1
    vy = r["vyh"]
    assert vy[vy["razdel"] == "mnozhitel"]["mesyac"].min() >= "2025-01"  # ячейки до 2025 года пусты


def test_h22_sloj_d_pust_i_ravnyj_pulu():
    r = gor(22)
    rez = pd.DataFrame(r["rez"]).set_index(["pravilo", "period"])["m17"]
    for per in ("full", "full_bez2022", "T2019"):
        assert rez[("A2_D", per)] == rez[("A2", per)] and rez[("E_bez_D", per)] == rez[("G3_bez_V", per)] == rez[("D_posle_smesi", per)]


# ---- таблицы ------------------------------------------------------------------------------------------------------------------------------
def panel_17(n=100):
    cal = pd.bdate_range("2022-01-03", periods=n + 1)
    P = pd.concat([pd.DataFrame(dict(ticker=f"T{i:02d}", date=cal[:-1], tp=cal[1:], rv=1e-4)) for i in range(17)], ignore_index=True)
    bad = P["tp"].isin([pd.Timestamp(d) for d in T.DATY_CELI])
    for c in ("f_harj", "f_lgbm", "f_xgb", "f_A2"):
        P[c] = P["rv"]
    P["f_G3"] = np.where(bad, P["rv"] / 10, P["rv"])
    return P, bad


def test_bez_dat_izvestnyj_otvet():
    P, bad = panel_17()
    komp = [dict(period=per, komponenta="lgbm", m17=0.36) for per in ("full", "full_bez2022", "T2019")]
    g3 = [x for x in T.bez_dat(1, P, komp) if x["ryad"] == "G3"][0]
    L = pd.Series(metr.qlike(P["f_G3"], P["rv"]))
    assert g3["m17_bez"] == 0.0 and g3["strok_udaleno"] == int(bad.sum()) == 34
    assert g3["m17"] == pytest.approx(float(L.groupby(P["ticker"]).mean().mean()), rel=1e-12)
    assert g3["dolya_rasstoyaniya"] == pytest.approx(g3["m17"] / (g3["m17"] - 0.292), rel=1e-12)
    assert [x for x in T.bez_dat(1, P, komp) if x["ryad"] == "A2"][0]["razn"] == 0.0


def test_m17_podvyborki_izvestnyj_otvet():
    P, bad = panel_17()
    P["f_x"] = np.where(P["tp"] > pd.Timestamp("2022-03-01"), P["rv"] * 2, P["rv"])
    m, nb, ns = T.m17_podvyborki(P, "f_x", P["tp"] > pd.Timestamp("2022-03-01"))
    assert nb == 17 and ns == int((P["tp"] > pd.Timestamp("2022-03-01")).sum())
    assert m == pytest.approx(0.5 - np.log(0.5) - 1, rel=1e-12)  # f = 2·rv → r = 0,5


def test_otkrytiya_i_popytki_pometka_i_schet():
    r = pd.DataFrame(gor(1)["rez"])
    pop = T.popytki(r)
    assert (pop["pometka"] == T.POMETKA).all() and "A2" not in set(pop["pravilo"]) and (pop["kartochka"] == "K05").all()
    o = T.otkrytiya(pop, K.K1_DIR.parent)
    assert (o["pometka"] == T.POMETKA).all() and o["vid"].eq("основное").sum() == 2  # G3 × (full, T2019) на h1
    assert (np.diff(o["nakop_chisla_full"]) >= 0).all() and o["nakop_pary_full"].iloc[-1] >= 43


# ---- свод реестров ------------------------------------------------------------------------------------------------------------------------
def reg_sint(tmp_path, s_otchet=("a", "b")):
    """Общие реестры круга 1 и два листа (a: К02, b: К03) с локальной нумерацией; у второго — общая пара с первым."""
    pop = pd.DataFrame(dict(nomer=[1, 2], krug=1, kartochka="K01", pravilo=["A1", "A2"], gorizont=1, period=["full", "full"], m17=[0.4, 0.37], pometka="x"))
    otk = pd.DataFrame(dict(nomer=[1, 2], krug=1, pravilo=["A1", "A2"], vid="правило", period="full", gorizont=1, nakop_pary_full=[1, 2], nakop_pary_T2019=0,
                            nakop_chisla_full=[1, 2], nakop_chisla_T2019=0))
    pop.to_csv(tmp_path / "POPYTKI.csv", index=False)
    otk.to_csv(tmp_path / "OTKRYTIYA.csv", index=False)
    for nm, kart, prav in (("a", "K02", ["X", "Y"]), ("b", "K03", ["Y", "Z"])):
        d = tmp_path / f"krug/{nm}"
        d.mkdir(parents=True)
        sp = pd.DataFrame(dict(nomer=[1, 2, 3, 4], krug=2, kartochka=kart, pravilo=[prav[0], prav[0], prav[1], prav[1]], gorizont=[1, 5, 1, 5],
                               period=["full", "full", "T2019", "full"], m17=[0.3, 0.31, 0.32, 0.33], pometka="p"))
        so = pd.DataFrame(dict(nomer=[1, 2, 3, 4], krug=2, pravilo=sp["pravilo"], vid="правило", period=sp["period"], gorizont=sp["gorizont"], nakop_pary_full=[9, 9, 9, 9],
                               nakop_pary_T2019=9, nakop_chisla_full=[9, 9, 9, 9], nakop_chisla_T2019=9))
        sp.to_csv(d / f"POPYTKI_{nm}.csv", index=False)
        so.to_csv(d / f"OTKRYTIYA_{nm}.csv", index=False)
        if nm in s_otchet:
            (d / "OTCHET.md").write_text("x", encoding="utf-8")
    return (("a", "krug/a", "K02"), ("b", "krug/b", "K03"), ("c", "krug/c", "K04"))


def test_svod_dobavlyaet_ne_menyaet_staroe_i_idempotenten(tmp_path):
    listy = reg_sint(tmp_path)
    do_p, do_o = (tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes()
    assert SV.svod(tmp_path, listy) == {"a": "добавлен", "b": "добавлен", "c": "нет файлов"}
    p, o = pd.read_csv(tmp_path / "POPYTKI.csv"), pd.read_csv(tmp_path / "OTKRYTIYA.csv")
    assert (tmp_path / "POPYTKI.csv").read_bytes().startswith(do_p) and (tmp_path / "OTKRYTIYA.csv").read_bytes().startswith(do_o)  # старые байты не тронуты
    assert p["nomer"].tolist() == list(range(1, 11)) and o["nomer"].tolist() == list(range(1, 11)) and p["kartochka"].tolist()[2:] == ["K02"] * 4 + ["K03"] * 4
    assert o[["nakop_pary_full", "nakop_pary_T2019", "nakop_chisla_full", "nakop_chisla_T2019"]].iloc[-1].tolist() == [5, 2, 8, 2]  # разбор счёта — в следующем тесте
    snimok = ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes())
    assert SV.svod(tmp_path, listy) == {"a": "уже есть", "b": "уже есть", "c": "нет файлов"}
    assert ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes()) == snimok  # повтор ничего не дублирует


def test_svod_schet_nakoplennyj_i_obshchaya_para_ne_dvoitsya(tmp_path):
    listy = reg_sint(tmp_path)
    SV.svod(tmp_path, listy)
    o = pd.read_csv(tmp_path / "OTKRYTIYA.csv")
    a, b = o.iloc[2:6].reset_index(drop=True), o.iloc[6:10].reset_index(drop=True)
    # круг 1: пары full A1, A2 (2), числа 2. Лист a: (X, full) новая — 3; (X, full) — число; (Y, T2019) — пара T2019; (Y, full) — новая 4
    assert a["nakop_pary_full"].tolist() == [3, 3, 3, 4] and a["nakop_pary_T2019"].tolist() == [0, 0, 1, 1]
    assert a["nakop_chisla_full"].tolist() == [3, 4, 4, 5] and a["nakop_chisla_T2019"].tolist() == [0, 0, 1, 1]
    # лист b: (Y, full) уже есть (из листа a) — пара не новая, число растёт; (Z, T2019) и (Z, full) — новые
    assert b["nakop_pary_full"].tolist() == [4, 4, 4, 5] and b["nakop_pary_T2019"].tolist() == [1, 1, 2, 2]
    assert b["nakop_chisla_full"].tolist() == [6, 7, 7, 8] and b["nakop_chisla_T2019"].tolist() == [1, 1, 2, 2]


def test_svod_pervyj_list_schet_ravnyj_lokalnomu_i_raskhozhdenie_vidno(tmp_path):
    listy = reg_sint(tmp_path)
    SV.svod(tmp_path, listy[:1])
    p = pd.read_csv(tmp_path / "POPYTKI.csv")
    p.loc[p["kartochka"] == "K02", "m17"] += 1e-6  # реестр разошёлся с листом — повтор называет это, не переписывает
    p.to_csv(tmp_path / "POPYTKI.csv", index=False)
    assert SV.svod(tmp_path, listy[:1]) == {"a": "РАСХОДИТСЯ"}


def test_svod_bez_otcheta_list_ostaetsya_na_sleduyushchij_zapusk(tmp_path):
    listy = reg_sint(tmp_path, s_otchet=("a",))
    assert SV.svod(tmp_path, listy) == {"a": "добавлен", "b": "нет файлов", "c": "нет файлов"}
    (tmp_path / "krug/b/OTCHET.md").write_text("x", encoding="utf-8")
    assert SV.svod(tmp_path, listy)["b"] == "добавлен" and SV.svod(tmp_path, listy)["a"] == "уже есть"


def test_svod_nastoyashchie_reestry_krug2_i_g3_v_kopii(tmp_path):
    """На копии строк круга 1 общих реестров (они — начало файлов): три листа круга 2 дописываются со сквозной нумерацией, счёт открытий нарастает монотонно."""
    import shutil
    for f in ("POPYTKI.csv", "OTKRYTIYA.csv"):
        x = pd.read_csv(SV.REG / f)
        x[x["krug"] == 1].to_csv(tmp_path / f, index=False)
    assert pd.read_csv(tmp_path / "POPYTKI.csv")["nomer"].tolist() == list(range(1, 316))
    for imya, rel, _ in SV.LISTY[:3]:
        d = tmp_path / rel
        d.mkdir(parents=True)
        for f in (f"POPYTKI_{imya}.csv", f"OTKRYTIYA_{imya}.csv", "OTCHET.md"):
            shutil.copy(SV.REG / rel / f, d / f)
    assert set(SV.svod(tmp_path, SV.LISTY[:3]).values()) == {"добавлен"}
    p, o = pd.read_csv(tmp_path / "POPYTKI.csv"), pd.read_csv(tmp_path / "OTKRYTIYA.csv")
    assert p["nomer"].tolist() == list(range(1, len(p) + 1)) and o["nomer"].tolist() == list(range(1, len(o) + 1))
    for c in SV.OTK_COLS[6:]:
        assert (np.diff(o[c]) >= 0).all()
    pul = pd.read_csv(SV.REG / "krug_2/pul/OTKRYTIYA_pul.csv")
    assert o[o["krug"] == 2].iloc[: len(pul)][SV.OTK_COLS[6:]].to_numpy().tolist() == pul[SV.OTK_COLS[6:]].to_numpy().tolist()  # первый лист: счёт равен локальному
