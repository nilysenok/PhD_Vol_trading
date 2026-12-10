"""Круг 22 (Z49, К25): вторая часть — сборка Г22 и кандидаты Г22р, С22р (`krug22.cepochki_sostava`) на настоящих рядах периода т2019 (лента 2017–2019).
Состав из одного слоя — K равен ряду слоя первой части (`G22_ohsh`, `G22_ohn`) побитно; Ох-ш + Ох-н — одна огибающая с объединением условий (ручная сборка); Рс-ш в составе — Э и Э⁰ после Рс-ш, на h22 в цепочке С вместо Рс (второго Рс нет), Sr = Kr·множитель Лп на ошибках Kr;
на h1 и h5 цепочка С — Лп поверх основы со слагаемым Др. Слой Рс-ш на т2019 не действует при оценке γ — проверяется с принудительной γ = 1. Каждый тест — один горизонт (хук снимает тест дольше 60 с)."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.gibrid import krug16_a as G, krug21 as K21, krug22 as K, krug7_g7 as G7, pravila_lp as LP, pravila_oh as OH, pravila_rssh as RS

PER = "T2019"


def podgotovka(h: int) -> tuple:
    df, cols = G.dannye(h, PER)
    ktx = K21.kontekst21()
    return df, cols, ktx, K.osnova(h, df, cols, ktx)


def ox_ruchnoj(ob: dict, h: int, us) -> np.ndarray:
    date, tp, rv, tid = ob["args"]
    d = ob["d"]
    L = OH.sloj_oh(date, tp, rv, tid, ob["E"], ob["E0"], OH.ln_h(d, h), d["f_lgbm"].to_numpy(float), d["f_xgb"].to_numpy(float), us)
    return G7.cepochka7(L["E"], L["E0"], ob["c"], 1, 1)[0]


def test_h1_odin_sloj_K_raven_ryadu_sloya_pervoj_chasti_ox_sh_ox_n_ob_usloviya_ili():
    df, cols, ktx, ob = podgotovka(1)
    F1 = K.schitat_h(1, df, cols, ktx)["F"]
    r = {s: K.cepochki_sostava(1, ob, ktx, s) for s in (("ohsh",), ("ohn",), ("ohsh", "ohn"), ())}
    np.testing.assert_array_equal(r[("ohsh",)]["K"], F1["G22_ohsh"])
    np.testing.assert_array_equal(r[("ohn",)]["K"], F1["G22_ohn"])
    np.testing.assert_array_equal(r[()]["K"], F1["G21"])
    np.testing.assert_array_equal(r[("ohsh", "ohn")]["K"], ox_ruchnoj(ob, 1, ("sh", "n")))  # объединение условий — одна огибающая
    assert np.abs(r[("ohsh",)]["K"] / r[()]["K"] - 1).max() > 0 and np.abs(r[("ohsh", "ohn")]["K"] / r[()]["K"] - 1).max() > 0  # на h1 в 2019 году слои действуют
    for s in r:
        assert (r[s]["Kr"] >= r[s]["K"]).all()  # слагаемое Др неотрицательно
        pre = r[s]["Kr"]
        date, tp, rv, tid = ob["args"]
        np.testing.assert_array_equal(r[s]["Sr"], pre * LP.mnozhiteli_lp(date, tp, rv, pre, 0)["m"])  # на h1 цепочка С — только Лп: Лп на ошибках основы со слагаемым Др


def test_h22_rs_sh_v_sostave_vmesto_rs_v_cepochke_s_i_ravenstvo_ruchnoj_sborke():
    df, cols, ktx, ob = podgotovka(22)
    r0, r1 = K.cepochki_sostava(22, ob, ktx, (), prinud=1.0), K.cepochki_sostava(22, ob, ktx, ("rssh",), prinud=1.0)
    date, tp, rv, tid = ob["args"]
    E, E0 = ob["E"], ob["E0"]
    L = RS.sloj_rssh(date, tp, rv, tid, E, E0, ob["s2"], K.ishodnyj_rs(ob, E, E0, 1.0)["gamma"])
    np.testing.assert_array_equal(r1["K"], G7.cepochka7(L["E"], L["E0"], ob["c"], 1, 1)[0])  # Рс-ш в Э и Э⁰ перед ДК и В4
    assert np.abs(r1["K"] / r0["K"] - 1).max() > 0  # слой действует (γ = 1 принудительно; на датах с широтой s² ≥ 0,5)
    pre = r1["Kr"]
    np.testing.assert_array_equal(r1["Sr"], pre * LP.mnozhiteli_lp(date, tp, rv, pre, 0)["m"])  # на h22 Рс-ш — в основе, второго Рс в цепочке С нет: слагаемое Др и Лп
    assert np.abs(r0["Sr"] / r1["Sr"] - 1).max() > 0  # цепочка С без Рс-ш содержит исходный Рс: другой ряд


def test_h5_sloj_rs_sh_i_ox_vmeste_poryadok_ox_zatem_rs_sh():
    df, cols, ktx, ob = podgotovka(5)
    r = K.cepochki_sostava(5, ob, ktx, ("ohsh", "ohn", "rssh"), prinud=1.0)
    date, tp, rv, tid = ob["args"]
    d = ob["d"]
    Lo = OH.sloj_oh(date, tp, rv, tid, ob["E"], ob["E0"], OH.ln_h(d, 5), d["f_lgbm"].to_numpy(float), d["f_xgb"].to_numpy(float), ("sh", "n"))
    L = RS.sloj_rssh(date, tp, rv, tid, Lo["E"], Lo["E0"], ob["s2"], K.ishodnyj_rs(ob, Lo["E"], Lo["E0"], 1.0)["gamma"])  # Рс-ш — на выходе Ох
    np.testing.assert_array_equal(r["K"], G7.cepochka7(L["E"], L["E0"], ob["c"], 1, 1)[0])
    pre = r["Kr"]
    np.testing.assert_array_equal(r["Sr"], pre * LP.mnozhiteli_lp(date, tp, rv, pre, 0)["m"])
