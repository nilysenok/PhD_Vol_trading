"""Круг 21 (Z48, К24): слой Лп-ш (`pravila_shir.sloj_lp` над `pravila_lp` и `pravila_lh`) на синтетике: v = σ²_d − σ̄²_d считается «в лоб» (известные строки tp ≤ d, центр — среднее известных ошибок, полураспад 22 даты), τᵛ — квантиль 95 % v строк с датой строго раньше d,
слой действует с 252 известных дат. Известный ответ: на спокойных датах множитель Лп-ш равен 1 (при том, что множитель Лп ≠ 1), на датах хвоста v (всплеск ошибок у всех бумаг) — множителю Лп; v — величина даты, поэтому доля бумаг 0 или 1.
Контроль — множитель и ряд v сдвинуты на 250 дат, τᵛ и широта по сдвинутому ряду. Мутация (б): порог 0 — множитель Лп-ш равен множителю Лп всегда."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.gibrid import pravila_shir as SH

TK, ND, BURST = 10, 420, 380
DATES = pd.bdate_range("2017-01-02", periods=ND + 2)


def sint_lp(burst: bool = True) -> dict:
    """Десять бумаг, 420 дат, tp — следующая сессия; прогноз f = 1, rv = exp(e): ошибки e малы (±0,05 и шум), с 380-й даты (burst) у всех бумаг ±0,8."""
    rng = np.random.default_rng(5)
    rows = [(t, j) for t in range(TK) for j in range(ND)]
    e = rng.normal(0.0, 0.05, len(rows)) + np.array([(0.8 if (burst and j >= BURST) else 0.0) * (1 if (t + j) % 2 else -1) for t, j in rows])
    return dict(date=np.array([DATES[j] for _, j in rows], "datetime64[ns]"), tp=np.array([DATES[j + 1] for _, j in rows], "datetime64[ns]"), tid=np.array([t for t, _ in rows]),
                rv=np.exp(e), f=np.ones(len(rows)), e=e, rows=rows)


def oracle(p: dict, sdvig: int = 0) -> dict:
    """v, τᵛ, широта и множитель Лп-ш по датам «в лоб» (дата j: известные строки — дата строки ≤ j − 1, т. к. tp = следующая сессия; известных дат j)."""
    e, dj = p["e"], np.array([j for _, j in p["rows"]])
    v, m = np.full(ND, np.nan), np.ones(ND)
    for j in range(126, ND):
        k = dj <= j - 1
        eb = e[k].mean()
        w = 0.5 ** ((j - dj[k]) / 22.0)
        v[j] = (w * (e[k] - eb) ** 2).sum() / w.sum() - ((e[k] - eb) ** 2).mean()
        m[j] = np.exp(0.5 * v[j])
    vs, ms = (np.roll(v, sdvig), np.roll(m, sdvig)) if sdvig else (v, m)
    shir = np.zeros(ND)
    for j in range(252, ND):
        past = np.repeat(vs[:j], TK)  # по строкам: 10 строк на дату
        past = past[np.isfinite(past)]
        if len(past):
            shir[j] = float(np.isfinite(vs[j]) and vs[j] > np.quantile(past, 0.95))
    return dict(v=vs, shirina=shir, m_lp=ms, m=np.where(shir >= 0.5, ms, 1.0))


def sloj(p: dict, sdvig: int = 0) -> dict:
    return SH.sloj_lp(p["date"], p["tp"], p["rv"], p["tid"], p["f"], sdvig)


def po_datam(p: dict, x) -> np.ndarray:
    """Значение по строкам → по датам (первая строка даты; величина даты у всех бумаг одна)."""
    dj = np.array([j for _, j in p["rows"]])
    x = np.asarray(x, float)
    out = np.full(ND, np.nan)
    for j in range(ND):
        s = x[dj == j]
        assert np.all((s == s[0]) | (np.isnan(s) & np.isnan(s[0]))), "величина даты разная у бумаг"
        out[j] = s[0]
    return out


def test_mnozhitel_lp_sh_raven_oraklu_v_lob_i_shirina_nol_ili_odin():
    p = sint_lp()
    o, L = oracle(p), sloj(p)
    np.testing.assert_allclose(po_datam(p, L["v"]), o["v"], atol=1e-12, equal_nan=True)
    np.testing.assert_array_equal(po_datam(p, L["shirina"]), o["shirina"])
    np.testing.assert_allclose(po_datam(p, L["m"]), o["m"], rtol=1e-12)
    np.testing.assert_allclose(po_datam(p, L["m_lp"]), o["m_lp"], rtol=1e-12)
    assert set(np.unique(L["shirina"])) <= {0.0, 1.0}  # v — величина даты: доля бумаг 0 или 1


def test_spokojnye_daty_mnozhitel_1_pri_mnozhitele_lp_ne_1_vspleske_oshibok_mnozhitel_lp():
    p = sint_lp()
    L = sloj(p)
    m, m_lp, sh = (po_datam(p, L[k]) for k in ("m", "m_lp", "shirina"))
    assert (sh == 1).sum() > 0 and (sh[:BURST] == 0).sum() > 100  # всплеск ошибок попадает в хвост v
    assert (m[sh == 0] == 1.0).all() and (m_lp[(sh == 0) & (np.arange(ND) >= 126)] != 1.0).all()
    np.testing.assert_array_equal(m[sh == 1], m_lp[sh == 1])
    assert (m_lp[sh == 1] > 1).all()  # в хвосте v > τᵛ > 0 → множитель Лп выше 1


def test_do_252_izvestnyh_dat_mnozhitel_lp_sh_ravnyj_1_hotya_lp_uzhe_dejstvuet():
    p = sint_lp()
    L = sloj(p)
    m, m_lp = po_datam(p, L["m"]), po_datam(p, L["m_lp"])
    assert (m[:252] == 1.0).all() and (m_lp[126:252] != 1.0).all()


def test_kontrol_sdvig_250_dat_shirina_po_sdvinutomu_ryadu():
    p = sint_lp()
    o, L = oracle(p, 250), sloj(p, 250)
    np.testing.assert_array_equal(po_datam(p, L["shirina"]), o["shirina"])
    np.testing.assert_allclose(po_datam(p, L["m"]), o["m"], rtol=1e-12)
    assert not np.array_equal(po_datam(p, L["m"]), po_datam(p, sloj(p)["m"]))  # контроль отличается от настоящего слоя


def test_bez_vspleska_oshibok_hvosta_pochti_net_i_mutaciya_b_porog_nol_slozhno_raven_lp(monkeypatch):
    p = sint_lp(burst=False)
    L = sloj(p)
    m, m_lp = po_datam(p, L["m"]), po_datam(p, L["m_lp"])
    assert (m != 1).sum() < (m_lp != 1).sum() / 3  # без всплеска слой срабатывает на малой доле дат
    monkeypatch.setattr(SH, "POROG", 0.0)
    L0 = sloj(p)
    np.testing.assert_array_equal(L0["m"], L0["m_lp"])  # порог 0 — условие выключено: слой равен Лп; на настоящем пороге это неверно
    assert not np.array_equal(L["m"], L["m_lp"])
