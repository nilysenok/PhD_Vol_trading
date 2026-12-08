"""Круг 12 (Z19, К15): цепочка Г12 на настоящих рядах и таблицы. «Прогноз на d не меняется при подмене всех rv с tp > d и с датой > d» — слои на всей истории h5 (13.09.2019, 16.03.2023) и цепочка с пулом в окнах; мутации (г) годовщина из того же года,
(д) событие индекса с `data_obyavleniya` > d в ячейке; источник скачков — ряд h1; принятие, Г12п, число скачков по годам и бумагам, справочная таблица."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug3_g3 as K3, krug6_g6 as G6, krug7_g7 as G7, krug12_g12 as G, krug12_tabl as T, pravila_in as PIN, pravila_p as PP, pravila_ps as PPS, pravila_sb as PSB

DATY = ("2019-09-13", "2023-03-16")


@lru_cache(maxsize=None)
def real(h=5):
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), "full")
    return df, cols, G.istochnik_h1("full"), PIN.zagruzit()


def seria(df, H, sob):
    """Слои Пс → Сб → Ин (все три) и ДК, В4 на всей истории: Э — геометрическое среднее трёх компонент с g², Э⁰ — без g²."""
    c = G6.kontekst(df)
    E0 = np.exp(np.log(df[list(PP.BAZA)].to_numpy(float)).mean(axis=1))
    E = E0 + c["g2"] * (c["gap"] == 1)
    Y, _ = G.sostoyaniya(df, H, sob)
    return G.cepochka12(E, E0, c, Y, (1, 1, 1), "x")


def utechka_sloi(df, H, sob, daty):
    a, out = seria(df, H, sob), 0.0
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        d2, H2, s2 = G.podmena12(df, list(PP.BAZA), H, sob, d)
        b = seria(d2, H2, s2)
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out = max(out, abs(a[0][ok] - b[0][ok]).max(), *(abs(a[1][k][ok] - b[1][k][ok]).max() for k in a[1]))
    return out


def test_utechka_sloi_na_nastoyashchih_ryadah_vsya_istoriya_h5():
    df, cols, H, sob = real()
    df = df[["ticker", "date", "tp", "rv", "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2", *PP.BAZA]].sort_values(["ticker", "date"]).reset_index(drop=True)
    a = seria(df, H, sob)
    assert all((a[1][f"m_{s}_x"] != 1).any() for s in G.SLOI_IM)  # все три слоя на настоящих рядах действуют
    assert utechka_sloi(df, H, sob, DATY) == 0.0


@pytest.mark.parametrize("d", DATY)
def test_utechka_cepochka_s_pulom_v_okne_h5(d):
    df, cols, H, sob = real()
    a, b = DATY_OKNA[d]
    sl = df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True)
    r = G.utechka(sl, cols, H, sob, (d,), 5)
    assert r["utechka"] == 0.0 and r["aktiven"] == 1.0


DATY_OKNA = G.DATY_UTECHKI


def test_mutaciya_d_sobytie_posle_d_v_cepochke_lovitsya(monkeypatch):
    df, cols, H, sob = real()
    a, b = DATY_OKNA["2023-03-16"]
    sl = df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True)
    with monkeypatch.context() as mp:
        mp.setattr(PIN, "izvestno", lambda o, dd: np.asarray(o, "datetime64[ns]") <= np.asarray(dd, "datetime64[ns]") + np.timedelta64(40, "D"))
        assert G.utechka(sl, cols, H, sob, ("2023-03-16",), 5)["utechka"] > 0


def test_mutaciya_g_godovshchina_iz_togo_zhe_goda_v_cepochke_lovitsya(monkeypatch):
    df, cols, H, sob = real()
    df = df[["ticker", "date", "tp", "rv", "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2", *PP.BAZA]].sort_values(["ticker", "date"]).reset_index(drop=True)
    with monkeypatch.context() as mp:
        mp.setattr(PSB, "godov_nazad", lambda: 0)
        assert utechka_sloi(df, H, sob, ("2019-09-13",)) > 0


def test_istochnik_skachkov_ryad_h1_g7p_i_granitsy():
    H = G.istochnik_h1("full")
    old = pd.read_parquet(G.K7_D / "G7p_full_h1.parquet")
    assert len(H) == len(old) and (H["tp"] <= pd.Timestamp("2026-02-27")).all() and (H["date"].dt.year >= 2017).all()
    t = G.istochnik_h1("T2019")
    assert (t[t["date"].dt.year <= 2018]["f"].to_numpy() == old[old["date"].dt.year <= 2018].sort_values(["ticker", "date"])["f"].to_numpy()).all()  # до 2019 года — общий прогон
    y = G.istochnik_h1("Y2026")
    assert y["date"].max() == pd.Timestamp("2026-02-02") and (y["tp"] <= pd.Timestamp("2026-02-03")).all()
    h5 = G7.pan7("full", 5)
    h5 = h5[h5["v_m17"] & (h5["rv"] > 0)].assign(f=lambda x: x["f_harj"])[["ticker", "date", "tp", "rv", "f"]]
    assert len(PPS.skachki(H)) > 100 and len(PPS.skachki(h5)) != len(PPS.skachki(H))  # ряд другого горизонта дал бы другой набор скачков (мутация (в))


def test_sostoyaniya_kontrol_perestavlyaet_yacheiki_i_chisla_strok_ps_sb_sovpadayut():
    df, cols, H, sob = real()
    Y, Yk = G.sostoyaniya(df, H, sob)
    assert (Y["ps"] != Yk["ps"]).any() and (Y["sb"] != Yk["sb"]).any() and (Y["in"] != Yk["in"]).any()
    assert np.bincount(Y["sb"]).tolist() == np.bincount(Yk["sb"]).tolist()  # циклический сдвиг флага не меняет число флагов
    assert (np.bincount(Y["ps"], minlength=4)[1:] > 0).all() and (np.bincount(Y["in"], minlength=3)[1:] > 0).all()


# ---- таблицы -----------------------------------------------------------------------------------------------------------------------------------
def rez_sint(v):
    """REZ в минимальном виде: (pravilo, h, period) → m17; v — словарь изменений к Г7п: {(слой, h, период): приращение}."""
    rows = []
    for h in (1, 5, 22):
        for per in ("full", "T2019"):
            rows.append(dict(pravilo="G7p", h=h, period=per, m17=0.3))
            for k, name in (("Ps", "G12_Ps"), ("Sb", "G12_Sb"), ("In", "G12_In")):
                rows.append(dict(pravilo=name, h=h, period=per, m17=0.3 + v.get((k, h, per), -0.001)))
                rows.append(dict(pravilo=name + "_k", h=h, period=per, m17=0.3 + 0.001))
    return pd.DataFrame(rows)


def test_prinyatie_i_g12p_izvestnyj_otvet():
    izm = {(L, h): True for L in ("Ps", "Sb", "In") for h in (1, 5, 22)}
    rd = rez_sint({("Ps", 22, "T2019"): +0.0005, ("Sb", 5, "full"): +0.0002})
    pr = T.prinyatie(rd, izm, T.kontrol(rd))
    assert pr["In"]["prinyat"] and not pr["Ps"]["prinyat"] and not pr["Sb"]["prinyat"]
    assert "на т2019 выше Г7п: h22" in pr["Ps"]["prichina"] and "на full не ниже Г7п: h5" in pr["Sb"]["prichina"]
    assert T.imya_g12p(pr) == "G12_In"
    assert T.prinyatie(rd, {**izm, **{("In", h): False for h in (1, 5, 22)}}, T.kontrol(rd))["In"]["prichina"] == "слой пуст на всех горизонтах"
    rk = rd.copy()
    rk.loc[rk["pravilo"] == "G12_In_k", "m17"] = 0.2  # контроль «выиграл» — слой не принят
    assert not T.prinyatie(rk, {(L, h): True for L in ("Ps", "Sb", "In") for h in (1, 5, 22)}, T.kontrol(rk))["In"]["prinyat"]
    assert T.imya_g12p({L: dict(prinyat=True) for L in ("Ps", "Sb", "In")}) == "G12" and T.imya_g12p({L: dict(prinyat=False) for L in ("Ps", "Sb", "In")}) == "G7p"


def test_skachki_opred_chisla_po_godam_i_bumagam():
    from tests.gl3v_gibrid.test_krug12_ps import sint_h1
    H, cal = sint_h1(nd=300, shipy={("A", 10): 4.0, ("A", 20): 9.0, ("B", 30): 5.0})
    t = T.skachki_opred({"s": H})
    g = t.set_index(["god", "ticker"])
    assert g.loc[(2018, "A"), "n_skachkov"] == 2 and g.loc[(2018, "B"), "n_skachkov"] == 1 and g.loc[(2018, "все"), "n_skachkov"] == 3
    assert g.loc[(2018, "все"), "n_strok_h1"] == sum(g.loc[(2018, t_), "n_strok_h1"] for t_ in "ABCD") and set(t["istochnik"]) == {"s"}
    assert abs(g.loc[(2018, "A"), "dolya_pct"] - 100 * 2 / g.loc[(2018, "A"), "n_strok_h1"]) < 1e-12
