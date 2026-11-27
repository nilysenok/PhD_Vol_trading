"""T4-T: V1c (исправленный V1): очистка валидации t⁺ ≤ 31.12.(Y−1) и шаг 2017 без заглядывания в тест (MT4-02, MT4-03)."""
import numpy as np
import pandas as pd

from tests.gl3v_t4_helpers import caught, channels_of, mutant, real, synth_frame

FIN = real("c1_final")
FR = synth_frame(0)
CH = channels_of(FR)


def _perturbed_y(after):
    f2 = FR.copy()
    m = (f2["tp"] > after).to_numpy()
    f2.loc[m, "y"] = 1.0    # огромные цели: если хоть одна такая пара попадёт в валидацию, выбор w / ML сдвинется
    return f2


def _v1c_pit(F):
    a, _ = F.v1c(FR, CH)
    b, _ = F.v1c(_perturbed_y(pd.Timestamp("2018-12-31")), CH)
    rows = (FR["date"].dt.year <= 2019).to_numpy()
    assert np.array_equal(a[rows], b[rows]), "цели с t⁺ > 31.12.2018 меняют V1c 2018–2019 (очистка валидации)"


def test_v1c_validation_purged_by_tplus():
    _v1c_pit(FIN)
    leak = mutant("v1_rule", ("<= pd.Timestamp(year, 12, 31)", "<= pd.Timestamp(year + 1, 12, 31)"), tag="purge_plus_year")
    assert caught(_v1c_pit, mutant("c1_final", tag="v1c_purge_plus_year", bind={"V": leak}))


def _v1c_2017(F):
    """Шаг 2017 (валидации нет): прогноз — среднее ML при w = 0,20, цели 2017 не используются."""
    a, _ = F.v1c(FR, CH)
    f2 = FR.copy()
    m = (f2["date"].dt.year == 2017).to_numpy()
    f2.loc[m, "y"] = np.where(np.arange(int(m.sum())) % 2 == 0, 1e-3, 1e-6)
    b, _ = F.v1c(f2, CH)
    r = m
    assert np.array_equal(a[r], b[r]), "прогноз 2017 зависит от целей 2017 (заглядывание шага 2017)"
    want = np.log(0.2 * np.exp(CH["H"]) + 0.8 * 0.5 * (np.exp(CH["X"]) + np.exp(CH["L"])))
    assert np.allclose(a[r], want[r], atol=1e-12), "2017: 0,2·F_HAR + 0,8·среднее(F_X, F_L) — в уровнях, как V1"


def test_v1c_2017_default_mean_and_mutant():
    _v1c_2017(FIN)
    assert caught(_v1c_2017, mutant("c1_final", ('default="mean"', 'default="lookahead"'), tag="v1c_2017_lookahead"))
