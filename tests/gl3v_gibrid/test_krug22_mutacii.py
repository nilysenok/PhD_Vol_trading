"""Круг 22 (Z49, К25): мутации (а)–(г) на синтетике — на немутированном коде известный ответ выполнен, на мутированном — нарушен (тест падает на подложенной ошибке).
(а) 99-й процентиль насыщения считается по всей выборке бумаги, включая будущее (`pravila_oh.protsentil_proshlyj`) — решение на d меняется при подмене прогнозов деревьев после d; (б) порог широты 0 (`pravila_shir.POROG`) — Ох-ш срабатывает при хвосте у одной бумаги из десяти (равен огибающей без условия);
(в) b и τ со строками дат позже d (`pravila_kr.nakopitelnoe_srednee`, `hvost.konec_proshlogo` по всей выборке) — поправка на d меняется при подмене H после d; (г) H другого горизонта (`pravila_oh.stolbec_h`) — ряд H не тот, огибающая не срабатывает там, где должна."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.gibrid import hvost as HV, pravila_kr as PK, pravila_oh as OH, pravila_shir as SH
from tests.gl3v_gibrid.test_krug22_oh_sintetika import DSTAR, ND, sint_oh, sloj, srabotal


def vsya_vyborka(x, tid, q=OH.Q_NAS, min_n=OH.MIN_PROSHLYH):
    """Мутация (а): процентиль по ВСЕМ строкам бумаги (и будущим), определён с `min_n`-й строки."""
    x, tid, out = np.asarray(x, float), np.asarray(tid), np.full(len(x), np.nan)
    for t in np.unique(tid):
        ix = np.flatnonzero(tid == t)
        out[ix[min_n:]] = np.quantile(x[ix], q)
    return out


def dln_do_d(p: dict, usloviya) -> np.ndarray:
    ok = np.array([j <= DSTAR for _, j in p["rows"]])
    return sloj(p, usloviya)["dln"][ok]


def utechka_nasyshcheniya() -> float:
    """Макс. |Δ dln| Ох-н на строках date ≤ d* между панелью A и панелью B, различающимися только прогнозами деревьев бумаги 3 ПОСЛЕ d* (в B они выше любого прошлого значения в десять раз)."""
    a = sint_oh({(3, DSTAR): 2.0}, sat={(3, DSTAR): "both"})
    b = sint_oh({(3, DSTAR): 2.0}, sat={(3, DSTAR): "both"})
    for j in range(DSTAR + 1, ND):
        i = b["rows"].index((3, j))
        b["f_lgbm"][i], b["f_xgb"][i] = 1e-2, 1e-2
    return float(np.abs(dln_do_d(a, ("n",)) - dln_do_d(b, ("n",))).max())


def utechka_b_tau() -> float:
    """Макс. |Δ dln| огибающей (без условия) на строках date ≤ d* между панелью A и панелью B, различающимися только H ПОСЛЕ d* (в B у всех бумаг подъём ln H на 2 на последних 15 датах)."""
    a = sint_oh({(3, DSTAR): 2.0})
    b = sint_oh({(3, DSTAR): 2.0} | {(t, j): 2.0 for t in range(10) for j in range(DSTAR + 5, ND)})
    return float(np.abs(dln_do_d(a, ()) - dln_do_d(b, ())).max())


def test_mutaciya_a_protsentil_po_vsej_vyborke_lovitsya(monkeypatch):
    assert utechka_nasyshcheniya() == 0.0  # прогнозы деревьев после d* на решение на d* не влияют
    p = sint_oh({(3, DSTAR): 2.0}, sat={(3, DSTAR): "both"})
    assert srabotal(p, sloj(p, ("n",))) == {(3, DSTAR)}
    monkeypatch.setattr(OH, "protsentil_proshlyj", vsya_vyborka)
    assert utechka_nasyshcheniya() > 0  # процентиль включил будущие прогнозы: на d* насыщение исчезло


def test_mutaciya_a_invariant_protsentilya_na_funkcii(monkeypatch):
    x = np.random.default_rng(3).lognormal(size=400)
    y = x.copy()
    y[300:] *= 10.0  # будущее после строки 299 подменено
    ok = lambda f: (f(x, np.zeros(400, int))[252:300], f(y, np.zeros(400, int))[252:300])
    a, b = ok(OH.protsentil_proshlyj)
    np.testing.assert_array_equal(a, b)
    monkeypatch.setattr(OH, "protsentil_proshlyj", vsya_vyborka)
    a, b = ok(OH.protsentil_proshlyj)
    assert not np.array_equal(a, b)


def test_mutaciya_b_porog_shiriny_nol_sloj_raven_ogibayushchej_bez_usloviya_i_lovitsya(monkeypatch):
    p = sint_oh({(3, DSTAR): 2.0})
    assert srabotal(p, sloj(p)) == set()
    monkeypatch.setattr(SH, "POROG", 0.0)
    assert srabotal(p, sloj(p)) == {(3, DSTAR)}  # условие выключено: срабатывает при хвосте у одной бумаги из десяти
    np.testing.assert_array_equal(sloj(p)["dln"], sloj(p, ())["dln"])  # слой равен огибающей без условия побитно


def test_mutaciya_v_b_i_tau_s_dannymi_pozzhe_d_lovitsya(monkeypatch):
    assert utechka_b_tau() == 0.0  # H после d* на поправку на d* не влияет
    monkeypatch.setattr(HV, "konec_proshlogo", lambda ds, T: np.full(T, len(ds)))  # τ — по всей выборке
    monkeypatch.setattr(PK, "nakopitelnoe_srednee", lambda x, dj, T: np.full(len(x), float(np.mean(x))))  # b — по всей выборке
    assert utechka_b_tau() > 0


def test_mutaciya_g_h_drugogo_gorizonta_lovitsya(monkeypatch):
    p = sint_oh({(t, DSTAR): 2.0 for t in range(6)})
    df = pd.DataFrame({"f_harj": np.exp(p["lnH"]), "f_h1_harj": p["E0"]})  # у HAR-J того же горизонта хвост, у HAR-J горизонта h1 — нет
    p = dict(p, lnH=OH.ln_h(df, 5))
    assert OH.stolbec_h(5) == "f_harj" and srabotal(p, sloj(p)) == {(t, DSTAR) for t in range(6)}
    monkeypatch.setattr(OH, "stolbec_h", lambda h: "f_h1_harj")
    p2 = dict(p, lnH=OH.ln_h(df, 5))
    assert srabotal(p2, sloj(p2)) == set()  # подмена H: огибающая не срабатывает там, где должна
