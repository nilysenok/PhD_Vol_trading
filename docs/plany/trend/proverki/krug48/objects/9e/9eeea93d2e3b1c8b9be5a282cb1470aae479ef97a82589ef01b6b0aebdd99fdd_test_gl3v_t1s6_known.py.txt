"""T1S6 (G3): известный ответ. Вложение на реальных dev-данных: m → 17 фиктивных = ряд Cjfe (S4) побитно; κ ≡ 0 (уровня нет) = ряд P1 (S4) побитно. Синтетика: на панели, где свободные члены
бумаг линейны по m, κ восстанавливается; без связи κ̂ ≈ 0; Cjg ≠ P1 при κ̂ ≠ 0 (мутант «регрессор потерян» ловится). Число параметров и признаков."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t1s4 import s4_spec as S4
from models_v2.gl3v.t1s6 import calc as C, spec as S

TOL_KAPPA, TOL_RECOVER = 0.20, 0.10  # допуски известного ответа: без связи |κ̂| ≤ 0,20; со связью |κ̂ − (1 − φ)| ≤ 0,10 (объявлены в тесте)
H = 5


PHI = 0.5  # ln RV_{t+5} = α_i + φ·ln RV_t + ε, α_i = (1 − φ)·μ_i: свободный член бумаги линеен по её уровню μ_i; истинный наклон при m ≈ μ_i около 1 − φ


def panel(spread: float, n: int = 3000, seed: int = 3, k: int = 12) -> pd.DataFrame:
    """Панель с разбросом уровней бумаг spread (sd μ_i); spread = 0 — у всех бумаг один свободный член (связи нет)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n)
    mu = -6.0 + spread * np.linspace(-1.5, 1.5, k)
    parts = []
    for i in range(k):
        x = np.full(n, mu[i])
        for t in range(5, n):
            x[t] = (1 - PHI) * mu[i] + PHI * x[t - 5] + 0.4 * rng.standard_normal()
        rv = np.exp(x)
        d = pd.DataFrame({"date": dates, "ticker": f"T{i}", "rv": rv, "jump": rv * 0.1 * rng.random(n)})
        d["jump_annualized"] = d["jump"] * 252
        for lag in (1, 5, 22):
            d[f"jump_lag{lag}"] = d["jump"].shift(lag)
        parts.append(d)
    return data._add_targets(pd.concat(parts).sort_values(["ticker", "date"]).reset_index(drop=True))


def real(name: str):
    f = S4.series_path(name, "KL0", "dev", 5)
    if not f.exists():
        pytest.skip(f"нет ряда {f.name}")
    return pd.read_parquet(f)


def test_embedding_dummies_equals_cjfe_bitwise_real():
    pd.testing.assert_frame_equal(C.series_of("dummies", H, "dev"), real("Cjfe"), check_exact=True)


def test_embedding_kappa_zero_equals_p1_bitwise_real():
    pd.testing.assert_frame_equal(C.series_of("none", H, "dev"), real("P1"), check_exact=True)


def test_parameter_and_feature_counts():
    sp = S.Spec()
    assert S.n_params(sp, "KL1") == 7 and S.n_params(sp, "KL0") == 6 and S.n_slopes(sp) == 5
    assert S.n_params(S.Spec("dummies"), "KL1") == 22 and S.n_params(S.Spec("none"), "KL1") == 6 and len(S.ids_of()) == 6


def test_kappa_is_recovered_when_intercepts_are_linear_in_level():
    """Свободные члены бумаг α_i = a + κ μ_i: κ̂ положителен и не нулевой; при κ = 0 — около нуля. Допуск TOL_KAPPA объявлен выше."""
    k1, k0 = C.kappa(panel(1.0, k=17), H, 2020), C.kappa(panel(0.0, k=17), H, 2020)
    assert abs(k0) <= TOL_KAPPA, k0  # зонд на 3 seeds и 3 шагах: |κ̂| ≤ 0,16 без связи
    assert abs(k1 - (1 - PHI)) <= TOL_RECOVER and k1 - k0 > 0.4, (k1, k0)  # зонд: 0,48–0,52 при истинных 0,5


def test_cjg_differs_from_p1_when_kappa_nonzero_and_mutant_lost_regressor_is_caught(monkeypatch):
    p = panel(1.0, k=17)
    a, p1 = C.base_forecast(p, "m", H, "dev"), C.base_forecast(p, "none", H, "dev")
    assert not np.array_equal(a["lnf"].to_numpy(), p1["lnf"].to_numpy())
    assert abs(C.kappa(p, H, 2020)) > 0.3
    # мутант «регрессор потерян»: x_of без столбца уровня — ряд совпал бы с P1 побитно, и контроль выше падает
    monkeypatch.setattr(C, "x_of", lambda q, level, lvl=None: C.C3.x_of(q, S.BASE_REGS))
    b = C.base_forecast(p, "m", H, "dev")
    assert np.array_equal(b["lnf"].to_numpy(), p1["lnf"].to_numpy())
