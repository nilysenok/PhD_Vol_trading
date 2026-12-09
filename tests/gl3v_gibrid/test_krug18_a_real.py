"""Круг 18, часть А (Z36, К21): настоящие ряды. Ступень 1 лестницы (три прохода, прежние правила, без уточнений) побитно равна рядам Г17д, Г17р, С17д, С17р круга 17 на h5 и h22 (тест 2019) — обёртка четырёх проходов ничего не меняет;
при пустом наборе фактов Г18д = Г7д, Г18р = Г7д, С18р = С18д; С18д = `cepochka_s.cepochka15`; новый факт меняет только свои строки (HYDR 2019 по У-25)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.gibrid import div_fakty4 as D4, krug16_a as G, krug17_a as A, krug18_a as K, pravila_ds as DS

K17 = ["G17d", "G17r", "S17d", "S17r"]


def stupen1(h: int, per: str = "T2019") -> dict:
    """Ступень 1 (3 прохода, все уточнения выключены): {имя ряда круга 17: |Δ| f против записанного ряда круга 17 на строках 2019 года}."""
    ktx = K.kontekst18(3, D4.NET)
    ctab = None if h == 5 else A.schitat_h(5, *G.dannye(5, per), ktx)["ctab"]
    P = G.panel(A.schitat_h(h, *G.dannye(h, per), ktx, ctab))
    P = P[P["date"].dt.year == 2019]
    out = {}
    for a in K17:
        old = pd.read_parquet(K.K17_D / f"{a}_{per}_h{h}.parquet")
        assert len(old) == len(P) and (old["ticker"].to_numpy() == P["ticker"].to_numpy()).all() and (old["date"].to_numpy() == P["date"].to_numpy()).all()
        out[f"{a}_h{h}"] = float(np.abs(P[f"f_{a}"].to_numpy() - old["f"].to_numpy()).max())
    return out


def test_stupen1_h5_pobitovo_ravna_krugu_17():
    assert stupen1(5) == {"G17d_h5": 0.0, "G17r_h5": 0.0, "S17d_h5": 0.0, "S17r_h5": 0.0}


def test_stupen1_h22_pobitovo_ravna_krugu_17():
    assert stupen1(22) == {"G17d_h22": 0.0, "G17r_h22": 0.0, "S17d_h22": 0.0, "S17r_h22": 0.0}  # слагаемое Др на h22 берёт c слоя ДК h5 того же среза


def test_pustoj_nabor_i_cepochka_s_sovpadayut_pobitovo():
    assert K.pustoj_nabor() == 0.0 and K.sverka_s() == 0.0


def test_novyj_fakt_menyaet_tolko_svoi_stroki_hydr_2019():
    """Известный ответ: решение HYDR (реестр 09.07.2019, размер 0,0367388 против 0,0367 в своде) по У-25 известно с 03.07.2019 (по прежнему правилу было известно раньше): флаг гэпа у строк HYDR с tp = 09.07.2019 и date < 03.07 пропадает (1 → 0),
    с 03.07 остаётся; остальные бумаги и даты не меняются."""
    df, _ = G.dannye(5, "T2019")
    df = df[(df["date"] >= "2019-06-01") & (df["date"] <= "2019-07-08")].reset_index(drop=True)
    k = {nazv: K.kontekst18(3, u) for nazv, u in (("net", D4.NET), ("u25", D4.Utochneniya(True, False, False)))}
    d = {nazv: DS.zamenit_ds(df, c["raw"], c["cal"], c["close"], c["S"]) for nazv, c in k.items()}
    ra = d["net"]["div_s_gap_tp"].to_numpy() != d["u25"]["div_s_gap_tp"].to_numpy()
    izm = d["u25"][ra]
    assert len(izm) == 1 and izm["ticker"].iloc[0] == "HYDR" and izm["date"].iloc[0] == pd.Timestamp("2019-07-01") and izm["tp"].iloc[0] == pd.Timestamp("2019-07-08")  # флаг — строка с tp = день гэпа (08.07.2019)
    assert izm["div_s_gap_tp"].iloc[0] == 0 and d["net"].loc[izm.index, "div_s_gap_tp"].iloc[0] == 1  # по прежнему правилу событие известно на 01.07, по У-25 — с 03.07
