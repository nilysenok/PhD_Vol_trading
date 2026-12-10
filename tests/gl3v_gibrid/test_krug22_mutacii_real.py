"""Круг 22 (Z49, К25): мутации (а) и (в) на настоящих рядах — проверка утечки `krug22.utechka_data` на немутированном коде даёт 0, на мутированном — больше 0.
(а) 99-й процентиль насыщения по всей выборке бумаги, включая будущее (`pravila_oh.protsentil_proshlyj`): расходятся процентили деревьев (`oh_plgbm`, `oh_pxgb`) и насыщение на строках до d; (в) b и τ со строками дат позже d (`pravila_kr.nakopitelnoe_srednee`, `hvost.konec_proshlogo` по всей выборке): расходятся x, τ.
Дата 24.02.2022, горизонт h5, окно 2021-01-04…2022-12-30 (короче основного окна проверки утечки: каждая мутация — отдельный тест, хук снимает тест дольше 60 с)."""
from __future__ import annotations

import numpy as np

from models_v2.gl3v.gibrid import hvost as HV, krug22 as K, pravila_kr as PK, pravila_oh as OH

OKNO = ("2021-01-04", "2022-12-30")


def utechka() -> float:
    return K.utechka_data("2022-02-24", gor=(5,), okno=OKNO)["utechka_h5_2022"]


def vsya_vyborka(x, tid, q=OH.Q_NAS, min_n=OH.MIN_PROSHLYH):
    """Мутация (а): процентиль по ВСЕМ строкам бумаги (и будущим), определён с `min_n`-й строки."""
    x, tid, out = np.asarray(x, float), np.asarray(tid), np.full(len(x), np.nan)
    for t in np.unique(tid):
        ix = np.flatnonzero(tid == t)
        out[ix[min_n:]] = np.quantile(x[ix], q)
    return out


def test_mutaciya_a_protsentil_po_vsej_vyborke_lovitsya_na_nastoyashchih_ryadah(monkeypatch):
    assert utechka() == 0.0
    monkeypatch.setattr(OH, "protsentil_proshlyj", vsya_vyborka)
    assert utechka() > 0


def test_mutaciya_v_b_i_tau_s_dannymi_pozzhe_d_lovitsya_na_nastoyashchih_ryadah(monkeypatch):
    monkeypatch.setattr(HV, "konec_proshlogo", lambda ds, T: np.full(T, len(ds)))  # τ — по всей выборке
    monkeypatch.setattr(PK, "nakopitelnoe_srednee", lambda x, dj, T: np.full(len(x), float(np.mean(x))))  # b (и s̄² слоя Рс) — по всей выборке
    assert utechka() > 0
