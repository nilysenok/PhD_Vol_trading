"""Круг 16, часть Б (Z28, К19): правило принятия не смягчено — слой принят, если ниже Г7д на full на всех непустых горизонтах, не выше на тесте 2019 (допуск 1e-12) и контроль выигрыша не даёт; порядок слоёв Г16б; ключи таблиц.
«Попробуй сломать»: т2019 выше на 1e-9, ничья на full, контроль лучше Г7д, пустой горизонт, все горизонты пусты, перепутанный знак приращения."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug16_b_tabl as T, svod_reestrov as SV

G ={1: 0.30, 5: 0.60, 22: 0.80}
T19 = {1: 0.22, 5: 0.34, 22: 0.40}


def rez(sloi: dict, kontroli: dict | None = None):
    """REZ из словаря {слой: (full по h, т2019 по h)}; контроль — {слой: full по h}; `G7d` — константы G, T19."""
    rows = [dict(pravilo="G7d", h=h, period=p, m17=(G if p == "full" else T19)[h]) for h in G for p in ("full", "T2019")]
    for L, (f, t) in sloi.items():
        rows += [dict(pravilo=T.SLOI[L][1], h=h, period="full", m17=f[h]) for h in G] + [dict(pravilo=T.SLOI[L][1], h=h, period="T2019", m17=t[h]) for h in G]
    for L, f in (kontroli or {}).items():
        rows += [dict(pravilo=T.KONTROL[L], h=h, period="full", m17=f[h]) for h in f]
    return pd.DataFrame(rows)


NIZHE = {1: G[1] - 0.01, 5: G[5] - 0.01, 22: G[22] - 0.01}
VYSHE = {h: G[h] + 0.01 for h in G}
T19_NIZHE = {h: T19[h] - 0.01 for h in G}
IZM = {(L, h): True for L in T.PORYADOK for h in G}


def test_prinyat_kogda_nizhe_na_full_t2019_ne_vyshe_kontrol_bez_vyigrysha():
    r = rez({L: (NIZHE, T19_NIZHE) for L in T.PORYADOK}, {L: VYSHE for L in T.PORYADOK})
    pr = T.prinyatie(r, IZM, T.kontrol_vse(r))
    assert all(pr[L]["prinyat"] for L in T.PORYADOK) and "контроль без выигрыша" in pr["Pu"]["prichina"]


def test_t2019_vyshe_na_1e_minus_9_ne_prinyat_a_na_1e_minus_13_prinyat():
    kont = {L: VYSHE for L in T.PORYADOK}
    for d, ok in ((1e-9, False), (1e-13, True), (0.0, True)):
        t = dict(T19) | {22: T19[22] + d}
        r = rez({L: (NIZHE, t) for L in T.PORYADOK}, kont)
        pr = T.prinyatie(r, IZM, T.kontrol_vse(r))["Pu"]
        assert pr["prinyat"] is ok and (ok or "на т2019 выше Г7д: h22" in pr["prichina"])


def test_nichya_na_full_ili_vyshe_ne_prinyat():
    kont = {L: VYSHE for L in T.PORYADOK}
    for f22 in (G[22], G[22] + 1e-9):
        f = dict(NIZHE) | {22: f22}
        r = rez({L: (f, T19_NIZHE) for L in T.PORYADOK}, kont)
        pr = T.prinyatie(r, IZM, T.kontrol_vse(r))["Osu"]
        assert not pr["prinyat"] and "на full не ниже Г7д: h22" in pr["prichina"]


def test_kontrol_s_vyigryshem_ne_prinyat_i_znak_pereputan():
    for kon22 in (G[22] - 1e-9, G[22] - 0.05):  # контроль ниже Г7д — «выигрыш дан»; ровно равный — выигрыша нет
        k = dict(VYSHE) | {22: kon22}
        r = rez({L: (NIZHE, T19_NIZHE) for L in T.PORYADOK}, {L: k for L in T.PORYADOK})
        pr = T.prinyatie(r, IZM, T.kontrol_vse(r))["Pu"]
        assert not pr["prinyat"] and "контроль дал выигрыш: h22" in pr["prichina"]
    k = dict(VYSHE) | {22: G[22]}
    r = rez({L: (NIZHE, T19_NIZHE) for L in T.PORYADOK}, {L: k for L in T.PORYADOK})
    assert T.prinyatie(r, IZM, T.kontrol_vse(r))["Pu"]["prinyat"]  # контроль не ниже Г7д — выигрыша нет


def test_pustoj_gorizont_ne_proveryaetsya_a_vse_pustye_ne_prinyat():
    f = {1: G[1] - 0.01, 5: G[5] - 0.01, 22: G[22] + 5.0}  # на h22 слой «хуже», но пуст — не считается
    izm = IZM | {(L, 22): False for L in T.PORYADOK}
    kont = {L: {1: G[1] + 0.01, 5: G[5] + 0.01} for L in T.PORYADOK}  # контроля на h22 нет
    r = rez({L: (f, T19_NIZHE) for L in T.PORYADOK}, kont)
    assert T.prinyatie(r, izm, T.kontrol_vse(r))["DKm"]["prinyat"]
    izm0 = {k: False for k in IZM}
    pr = T.prinyatie(r, izm0, T.kontrol_vse(r))["Pu"]
    assert not pr["prinyat"] and "слой пуст на всех горизонтах" in pr["prichina"]


def test_poryadok_sloev_garantiya_pu_osu_dkm_i_ryady_g16b():
    assert T.PORYADOK == ("Pu", "Osu", "DKm") and T.SLOI["Pu"] == ("Пу", "G16b_Pu") and T.KONTROL["DKm"] == "G16b_DKm_k"
    P = pd.DataFrame(dict(f_G7d=[1.0, 2.0], f_G16b=[1.0, 2.0], f_G16b_Pu=[1.0, 2.0], f_G16b_Pu_k=[1.0, 2.0], pu_m=[1.0, 1.0]))
    assert T.varianty_h(P) == ("G7d", "G16b", "G16b_Pu", "G16b_Pu_k")


def test_izmenil_pust_esli_ryad_raven_g7d_do_1e_minus_12():
    n = 5
    Pf = {h: pd.DataFrame({"f_G7d": np.ones(n), **{f"f_{v}": np.ones(n) * (1 + (1e-13 if L == "DKm" else 1e-6)) for L, (_, v) in T.SLOI.items()}}) for h in (1, 5, 22)}
    izm = T.izmenil(Pf)
    assert all(izm[("Pu", h)] and izm[("Osu", h)] and not izm[("DKm", h)] for h in (1, 5, 22))


def test_yachejki_do_i_posle_usecheniya_po_godam():
    n = 6
    P = pd.DataFrame(dict(date=pd.to_datetime(["2018-03-05"] * 3 + ["2018-12-03"] * 3), pu_yach=[1.0, 1.0, 2.0] * 2, pu_m=[1.1, 1.1, 1.3, 1.2, 1.2, 1.5], pu_m0=[1.2, 1.2, 1.4, 1.3, 1.3, 1.9],
                          pu_n=[10, 12, 7, 20, 25, 9], pu_q=[3.0, 3.0, 3.0, 3.5, 3.5, 3.5], osu_yach=np.zeros(n), osu_m=np.ones(n), osu_m0=np.ones(n), osu_n=np.zeros(n), osu_q=np.full(n, np.nan)))
    rows = pd.DataFrame(T.yachejki(1, P))
    x = rows[(rows["sloj"] == "Пу") & (rows["yach"] == 1)].iloc[0]
    assert (rows["sloj"] == "Пу").sum() == 2 and (rows["sloj"] == "Осу").sum() == 0
    assert x["mnozhitel_do"] == pytest.approx(1.25) and x["mnozhitel_posle"] == pytest.approx(1.15) and x["posle_dekabr"] == 1.2 and x["do_dekabr"] == 1.3 and x["n_izvestnyh_dekabr"] == 25 and x["kvantil_dekabr"] == 3.5
    P.loc[0, "pu_m"] = 9.0  # множитель меняется внутри месяца — отказ
    with pytest.raises(ValueError):
        T.yachejki(1, P)


def test_svod_list_k16b_otchet_B_i_povtor_nichego_ne_dublirue(tmp_path):
    assert SV.LISTY_ITOG16B[-1] == ("k16b", "krug_16", "K19B") and SV.LISTY_ITOG16B[:-1] == SV.LISTY_ITOG15 and SV.svod.__defaults__[1] == SV.LISTY_ITOG16B
    pop = pd.DataFrame(dict(nomer=[1, 2], krug=1, kartochka="K01", pravilo=["A1", "A2"], gorizont=1, period=["full", "full"], m17=[0.4, 0.37], pometka="x"))
    otk = pd.DataFrame(dict(nomer=[1, 2], krug=1, pravilo=["A1", "A2"], vid="правило", period="full", gorizont=1, nakop_pary_full=[1, 2], nakop_pary_T2019=0, nakop_chisla_full=[1, 2], nakop_chisla_T2019=0))
    pop.to_csv(tmp_path / "POPYTKI.csv", index=False)
    otk.to_csv(tmp_path / "OTKRYTIYA.csv", index=False)
    d = tmp_path / "krug_16"
    d.mkdir()
    sp = pd.DataFrame(dict(nomer=[1, 2], krug=16, kartochka="K19B", pravilo=["G16b_Pu", "G16b_Pu_k"], gorizont=[1, 1], period=["full", "full"], m17=[0.29, 0.30], pometka="p"))
    so = pd.DataFrame(dict(nomer=[1, 2], krug=16, pravilo=sp["pravilo"], vid="основное", period=sp["period"], gorizont=sp["gorizont"], nakop_pary_full=9, nakop_pary_T2019=9, nakop_chisla_full=9, nakop_chisla_T2019=9))
    sp.to_csv(d / "POPYTKI_k16b.csv", index=False)
    so.to_csv(d / "OTKRYTIYA_k16b.csv", index=False)
    k = SV.LISTY_ITOG16B[-1:]
    (d / "OTCHET.md").write_text("отчёт части А — не отчёт листа", encoding="utf-8")
    assert SV.svod(tmp_path, k) == {"k16b": "нет файлов"}  # лист ждёт именно OTCHET_B.md
    (d / "OTCHET_B.md").write_text("x", encoding="utf-8")
    assert SV.svod(tmp_path, k) == {"k16b": "добавлен"}
    snimok = ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes())
    assert SV.svod(tmp_path, k) == {"k16b": "уже есть"}
    assert ((tmp_path / "POPYTKI.csv").read_bytes(), (tmp_path / "OTKRYTIYA.csv").read_bytes()) == snimok
