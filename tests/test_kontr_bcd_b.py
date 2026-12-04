"""K2 / G3: множитель подхода B — известный ответ (ручной расчёт) и подложенные ошибки."""
import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr import pozicii_a, pozicii_b

# ручной расчёт: σ = [0,02; 0,01; 0,04], медиана 0,02 → сырой масштаб (0,02/σ)^0,5 = [1; √2; √0,5];
# EWM(span 5): α = 1/3, s_t = Σ(2/3)^k x_{t−k} / Σ(2/3)^k
RUCHNOJ = [1.0, 1.248528137423857, 0.9920653897325]


def test_mnozhitel_izvestnyj_otvet():
    s = pozicii_b.mnozhitel([0.02, 0.01, 0.04], 0.02)
    assert s == pytest.approx(RUCHNOJ, abs=1e-12)


def test_mnozhitel_net_sigmy_daet_edinicu_i_gamma_polovina():
    s = pozicii_b.mnozhitel([np.nan, 0.0, 0.08], 0.02)           # нет σ или σ < 1e-8 → масштаб 1
    assert s[0] == 1.0 and s[1] == 1.0
    # (0,02/0,08)^0,5 = 0,5 на последней дате (вес 1), на двух прежних — 1 (веса 2/3 и 4/9): (0,5 + 2/3 + 4/9) / (1 + 2/3 + 4/9)
    assert s[2] == pytest.approx((0.5 + 2 / 3 + 4 / 9) / (1 + 2 / 3 + 4 / 9), abs=1e-12)


def test_mediana_perioda_ignoriruet_nan_i_nuli():
    assert pozicii_b.mediana_perioda([np.nan, 0.0, 0.01, 0.03, 0.05]) == 0.03


def test_mediana_do_dnya_strogo_do_daty():
    dp = pd.to_datetime(["2022-01-03", "2022-01-04", "2022-01-05", "2022-01-06"])
    z = [0.01, 0.03, 0.05, 0.09]
    m = pozicii_b.mediana_do_dnya(dp, z, pd.to_datetime(["2022-01-03", "2022-01-04", "2022-01-06", "2022-01-07"]))
    assert np.isnan(m[0])                                   # до первой строки — нет истории
    assert list(m[1:]) == [0.01, 0.03, 0.04]                # 04.01: [0,01]; 06.01: median(0,01; 0,03; 0,05); 07.01: четыре строки


def test_primenit_b_okrugleniya_i_znak():
    a = pd.DataFrame({"date": pd.to_datetime(["2022-01-03", "2022-01-04"]), "ticker": "X", "strategy": "S1", "year": 2022,
                      "position": [1.0, -1.0], "daily_gross_return": [0.01, -0.01]})
    s = pd.Series([1.248528137423857, 0.9920653897325], index=a["date"])
    b = pozicii_b.primenit_b(a, s)
    assert list(b["position"]) == [1.248528, -0.992065] and list(b["daily_gross_return"]) == [0.01248528, -0.00992065]


def _ctx_pechat():
    """Длинная история (2017–2021) с σ = 0,1; на периоде σ = [0,02; 0,01; 0,04], затем 0,02. Медиана периода 0,02,
    медиана всего ряда 0,1 (история длиннее периода)."""
    daty = pd.bdate_range("2017-01-02", "2026-01-05")
    sig = np.full(len(daty), 0.1)
    swf, _ = pozicii_a.zagruzit_kod()
    n0, n1 = swf._year_bounds(daty, 2022)[0], swf._year_bounds(daty, 2026)[0]
    sig[n0:n1] = 0.02
    sig[n0:n0 + 3] = [0.02, 0.01, 0.04]
    return {"dates": daty, "sigma": {"h5": sig}}, n0


def _pechat_ok():
    ctx, n0 = _ctx_pechat()
    s = pozicii_b.mnozhiteli_b(ctx, None, False)
    return s.index[0] == ctx["dates"][n0] and np.allclose(s.iloc[:3].to_numpy(), RUCHNOJ, atol=1e-12)


def test_mnozhiteli_b_pechat_izvestnyj_otvet():
    assert _pechat_ok()


def test_mutaciya_mediana_po_vsemu_ryadu_lovitsya(monkeypatch):
    ctx, _ = _ctx_pechat()
    monkeypatch.setattr(pozicii_b, "mediana_perioda", lambda sigma: float(np.median(ctx["sigma"]["h5"])))   # весь ряд
    assert not _pechat_ok()


def test_mutaciya_span_10_lovitsya(monkeypatch):
    orig = pozicii_b.mnozhitel
    monkeypatch.setattr(pozicii_b, "mnozhitel", lambda sigma, med: orig(sigma, med, span=10))
    assert not _pechat_ok()


def test_mutaciya_gamma_1_lovitsya(monkeypatch):
    orig = pozicii_b.mnozhitel
    monkeypatch.setattr(pozicii_b, "mnozhitel", lambda sigma, med: orig(sigma, med, gamma=1.0))
    assert not _pechat_ok()


def _ctx_bez_zagl():
    """Две строки истории (0,01 и 0,03) и σ периода = 0,04: медиана строго до 03.01.2022 равна 0,02."""
    daty = pd.bdate_range("2021-12-30", "2026-01-05")
    sig = np.full(len(daty), 0.04)
    sig[:2] = [0.01, 0.03]
    prog = pd.DataFrame({"date": daty, "sigma_h5": sig})
    return {"dates": daty, "sigma": {"h5": sig}}, prog


def _bez_zagl_ok():
    ctx, prog = _ctx_bez_zagl()
    s = pozicii_b.mnozhiteli_b(ctx, prog, True)
    return s.index[0] == pd.Timestamp("2022-01-03") and np.allclose(s.iloc[:2].to_numpy(), [0.7071067811865476, 0.802457954745282],
                                                                     atol=1e-12)


def test_b_bez_zagliadyvaniya_izvestnyj_otvet():
    assert _bez_zagl_ok()


def test_mutaciya_b_bez_zagl_vidit_tekushchij_den_lovitsya(monkeypatch):
    def s_tekushchim(daty_prognoza, znach, daty):                 # side="right": строка текущей даты входит в медиану
        dp = pd.to_datetime(daty_prognoza).values
        z = np.asarray(znach, dtype=float)
        k = np.searchsorted(dp, pd.to_datetime(daty).values, side="right")
        return np.array([np.median(z[:i]) if i else np.nan for i in k])
    monkeypatch.setattr(pozicii_b, "mediana_do_dnya", s_tekushchim)
    assert not _bez_zagl_ok()


def test_mutaciya_b_bez_zagl_ravno_pechatnomu_lovitsya(monkeypatch):
    """Если «без заглядывания» молча считает медиану по периоду — тест на известный ответ падает."""
    monkeypatch.setattr(pozicii_b, "mediana_do_dnya",
                        lambda dp, z, daty: np.full(len(daty), float(np.nanmedian(z))))
    assert not _bez_zagl_ok()
