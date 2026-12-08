"""Круг 10 (Z15, К13): слой Р — прогнозы закрытых компонент других горизонтов на ту же дату как входы пула. Известный ответ (значение по ключу (ticker, date)), состав столбцов по горизонтам, пропуски и повторы, одиночные пропуски,
проверка сдвига (утечка ловится), «столбец на d не меняется при подмене прогнозов источника со строк date > d»; мутация (г) прогноз другого горизонта с даты d + 1; настоящие панели: Р против готовых столбцов панели h22."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.gibrid import krug7_g7 as G7, krug10_g10 as G, pravila_p as PP, pravila_r as PR


def sint_src(nt=3, nd=60, g=5):
    """Источник горизонта g: значение f_<модель> = g·1000 + 100·бумага + 10·модель + дата/1000 (по значению видно, откуда оно)."""
    cal = pd.bdate_range("2018-01-02", periods=nd)
    rows = [dict(ticker=f"T{i}", date=cal[j], **{f"f_{m}": g * 1000 + 100 * i + 10 * k + j / 1000 for k, m in enumerate(PR.MODELI)}) for i in range(nt) for j in range(nd)]
    return pd.DataFrame(rows)


def srcs():
    return {5: sint_src(g=5), 22: sint_src(g=22)}


def df_base():
    return sint_src(g=1)[["ticker", "date"]].assign(rv=1.0)


def test_sostav_stolbcov_po_gorizontam():
    assert PR.imena(1) == [f"f_h{g}_{m}" for g in (5, 22) for m in ("harj", "lgbm", "xgb")] and len(PR.imena(5)) == 3 and PR.imena(22) == []
    assert PR.imena(5) == ["f_h22_harj", "f_h22_lgbm", "f_h22_xgb"] and PR.DRUGIE == {1: (5, 22), 5: (22,), 22: ()}


def test_sobrat_znachenie_na_tu_zhe_datu_po_klyuchu_i_poryadok_strok():
    df = df_base()
    out = PR.sobrat(1, df, srcs())
    assert len(out) == len(df) and (out[["ticker", "date"]].to_numpy() == df[["ticker", "date"]].to_numpy()).all()  # порядок и число строк прежние
    for g in (5, 22):
        for k, m in enumerate(PR.MODELI):
            exp = g * 1000 + 100 * out["ticker"].str[1].astype(int) + 10 * k + (out["date"].map({d: j for j, d in enumerate(sorted(df["date"].unique()))}) / 1000)
            np.testing.assert_allclose(out[f"f_h{g}_{m}"], exp, rtol=0, atol=1e-9)  # значение той же даты d, не d ± 1
    assert list(PR.sobrat(5, df, srcs()).columns[-3:]) == PR.imena(5) and list(PR.sobrat(22, df, srcs()).columns) == list(df.columns)


def test_sobrat_otkaz_na_povtory_i_propuski_i_otricatelnye():
    df = df_base()
    s = srcs()
    s[5] = pd.concat([s[5], s[5].iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError):
        PR.sobrat(1, df, s)  # повтор (ticker, date) в источнике
    s = srcs()
    s[22] = s[22].iloc[5:]  # у первой бумаги нет первых пяти дат
    out = PR.sobrat(1, df, s)
    assert out["f_h22_harj"].isna().sum() == 5 and out["f_h5_harj"].isna().sum() == 0
    with pytest.raises(ValueError):
        PR.otobrat(1, out, True)  # full: пропуск — отказ
    ok, bad = PR.otobrat(1, out, False)  # T2019 и 2026: столбец вне пула
    assert set(bad) == {c for c in PR.imena(1) if "h22" in c} and set(ok) == {c for c in PR.imena(1) if "h5" in c}
    neg = PR.sobrat(1, df, srcs())
    neg.loc[3, "f_h5_xgb"] = -1.0
    with pytest.raises(ValueError):
        PR.otobrat(1, neg, True)


def test_zapolnit_tolko_odinochnye_propuski_predydushchej_strokoj_toj_zhe_bumagi():
    out = PR.sobrat(5, df_base(), srcs())
    n = len(out) // 3
    out.loc[5, "f_h22_harj"] = np.nan  # одиночный
    out.loc[10:11, "f_h22_lgbm"] = np.nan  # два подряд
    out.loc[n, "f_h22_xgb"] = np.nan  # первая строка второй бумаги: предыдущей строки той же бумаги нет
    f, k = PR.zapolnit(5, out)
    assert f.loc[5, "f_h22_harj"] == out.loc[4, "f_h22_harj"] and np.isnan(f.loc[11, "f_h22_lgbm"]) and f.loc[10, "f_h22_lgbm"] == out.loc[9, "f_h22_lgbm"] and np.isnan(f.loc[n, "f_h22_xgb"]) and k == 2
    assert np.isnan(out.loc[5, "f_h22_harj"])  # исходная таблица не изменена


# ---- сдвиг и утечка ---------------------------------------------------------------------------------------------------------------------------
def utechka_r_sint(daty):
    """Макс. |Δ| столбцов Р на строках с датой ≤ d при подмене значений источников со строк date > d."""
    df, base, out = df_base(), PR.sobrat(1, df_base(), srcs()), 0.0
    for d in daty:
        d = pd.Timestamp(d)
        s2 = {g: s.assign(**{c: np.where(s["date"] > d, s[c] * 1.7, s[c]) for c in s if c.startswith("f_")}) for g, s in srcs().items()}
        b = PR.sobrat(1, df, s2)
        ok = (df["date"] <= d).to_numpy()
        out = max(out, float(np.abs(base.loc[ok, PR.imena(1)].to_numpy() - b.loc[ok, PR.imena(1)].to_numpy()).max()))
    return out


DATY = ("2018-02-09", "2018-03-02")


def test_utechka_sintetika_dve_daty_i_mutaciya_g(monkeypatch):
    assert utechka_r_sint(DATY) == 0.0
    with monkeypatch.context() as mp:
        mp.setattr(PR, "SDVIG_R", 1)  # мутация (г): прогноз другого горизонта с даты d + 1
        assert utechka_r_sint(DATY) > 1.0
        out = PR.sobrat(1, df_base(), srcs())
        assert out.loc[0, "f_h5_harj"] == sint_src(g=5).loc[1, "f_harj"]  # в строке даты d — значение следующей строки
    assert PR.SDVIG_R == 0


def sint_sdvig(n=300, seed=0):
    """Бумага с n днями; h1-панель: строка k — дата d_k, tp = d_{k+1}, rv — RV дня tp. Возвращает панель и таблицу столбцов: ряд знает день d (честный) и ряд знает день d + 1 (утечка)."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2018-01-02", periods=n + 1)
    ln = np.cumsum(rng.normal(0, 0.3, n + 1)) * 0.2 + rng.normal(0, 0.5, n + 1)  # lnRV дня cal[k]
    p1 = pd.DataFrame(dict(ticker="A", date=cal[:-1], tp=cal[1:], rv=np.exp(ln[1:])))
    f = pd.DataFrame(dict(ticker="A", date=cal[:-1], f_chestnyj=np.exp(ln[:-1] + rng.normal(0, 0.2, n)), f_utechka=np.exp(ln[1:] + rng.normal(0, 0.2, n))))
    return p1, f


def test_proverka_sdviga_lovit_utechku():
    p1, f = sint_sdvig()
    t = PR.proverka_sdviga(f, ["f_chestnyj", "f_utechka"], p1).set_index("stolbec")
    assert t.loc["f_chestnyj", "smax"] == 0 and t.loc["f_chestnyj", "verdikt"] == "ок"  # максимум на последнем известном дне
    assert t.loc["f_utechka", "smax"] == 1 and t.loc["f_utechka", "verdikt"] == "утечка?"  # столбец знает завтрашний день


# ---- настоящие панели -------------------------------------------------------------------------------------------------------------------------
def net_paneli():
    return not (G7.PANEL_R7 / "PANEL_R7_full_h22.parquet").exists()


def test_real_r_protiv_paneli_h22_i_sobrannyj_pul_h1():
    if net_paneli():
        pytest.skip("нет панелей panel_r7")
    assert G.sverka_r() == 0.0  # h5-ряд источника = готовые f_h5_* панели h22 по ключу (ticker, date): ключ даты тот же
    df, cols, cols_r, info = G.dannye10(1, "full")
    assert cols_r == cols + PR.imena(1) and info == dict(otbroshennye=[], zapolneno=4)  # f_h22_lgbm: 4 строки, где цель h22 в выходной день
    assert df[PR.imena(1)].notna().all().all() and (df[PR.imena(1)] > 0).all().all() and set(PP.BAZA) <= set(cols)
    df5, c5, cr5, i5 = G.dannye10(5, "full")
    assert cr5 == c5 + PR.imena(5) and i5["zapolneno"] == 4
    df22, c22, cr22, i22 = G.dannye10(22, "full")
    assert cr22 == c22 and i22 == dict(otbroshennye=[], zapolneno=0)  # в h22 Р пуст
    assert G.utechka_r(df[["ticker", "date"]], ("2022-01-14", "2018-07-02"), 1) == 0.0


def test_real_proverka_sdviga_r_ne_utechka():
    if net_paneli():
        pytest.skip("нет панелей panel_r7")
    t = G.sdvig_tabl()
    assert len(t) == 9 and (t["smax"] != 1).all() and (t["n"] > 30000).all()
