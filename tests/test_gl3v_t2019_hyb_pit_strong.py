"""Р4-TT: сильная PIT-проверка гибрида теста 2019 (замечание VERIFY_R4C к `t2019h.pit_check`).

Константа ×3 на закрытых парах прогноз не меняет (сдвиг ln A убирает нормировка), поэтому `pit_check` чувствительность не доказывает.
Здесь возмущение — случайный логнормальный множитель по строкам. Пары с t⁺ > 2018-12-31 прогноз 2019 менять не вправе;
тот же множитель на закрытых парах обязан его менять (контроль чувствительности); мутант «закрыто + 1» обязан ловиться.
"""
import numpy as np
import pandas as pd

from models_v2.gl3v.t4c4 import t2019h

EDGE = pd.Timestamp("2018-12-31")


def _synth(n_tick: int = 3, start: str = "2017-01-02") -> pd.DataFrame:
    rng, days, parts = np.random.default_rng(11), pd.bdate_range(start, "2019-12-31"), []
    for k in range(n_tick):
        y = np.exp(rng.normal(-8.0, 0.3, len(days) - 1))
        parts.append(pd.DataFrame({"date": days[:-1], "ticker": f"T{k}", "tp": days[1:], "y": y, "lf0": np.log(y) + rng.normal(0, 0.2, len(y)),
                                   "xD": rng.normal(size=len(y))}))
    return pd.concat(parts).sort_values(["date", "ticker"]).reset_index(drop=True)


def _perturb(fr: pd.DataFrame, rows: np.ndarray, seed: int = 5) -> pd.DataFrame:
    """Случайный логнормальный множитель (свой для каждой строки) у выбранных строк."""
    mult = np.exp(np.random.default_rng(seed).normal(0.0, 0.7, len(fr)))
    return fr.assign(y=np.where(rows, fr["y"].to_numpy(float) * mult, fr["y"].to_numpy(float)))


def _gap(fr, alt, build=t2019h.steps) -> float:
    m = (fr["date"].dt.year == 2019).to_numpy()
    return float(np.abs(t2019h.forecast(alt, build)[m] - t2019h.forecast(fr, build)[m]).max())


def _closed_plus(edge: pd.Timestamp):
    def build(fr):
        sts = t2019h.steps(fr)
        return sts[:-1] + [sts[-1]._replace(train=fr.index[fr["tp"] <= edge].to_numpy())]
    return build


def test_random_multiplier_on_open_pairs_does_not_change_2019_forecast():
    fr = _synth()
    open_ = (fr["tp"] > EDGE).to_numpy()
    assert open_.sum() > 0 and (~open_).sum() > 0
    assert _gap(fr, _perturb(fr, open_)) == 0.0  # побитно: открытые к шагу 2019 пары прогноз не видят


def test_same_multiplier_on_closed_pairs_must_change_forecast_sensitivity_control():
    fr = _synth()
    closed = (fr["tp"] <= EDGE).to_numpy()
    assert _gap(fr, _perturb(fr, closed)) > 1e-6  # контроль: детектор не слепой; если он 0, проверка выше ничего не доказывает
    # слабость старой проверки: константа ×3 на закрытых парах — на порядки слабее случайного множителя
    const = fr.assign(y=np.where(closed, fr["y"].to_numpy(float) * 3.0, fr["y"].to_numpy(float)))
    assert _gap(fr, const) < 1e-6 < _gap(fr, _perturb(fr, closed))  # измерено 28.11: константа 1,8e-9, случайный множитель 7,0e-4


def test_mutation_closed_plus_one_is_caught_by_random_multiplier():
    fr = _synth()
    open_ = (fr["tp"] > EDGE).to_numpy()
    for edge in (pd.Timestamp("2019-01-02"), pd.Timestamp("2019-03-29"), pd.Timestamp("2019-09-30")):
        assert _gap(fr, _perturb(fr, open_), _closed_plus(edge)) > 1e-6, edge  # обучение видит открытые пары — прогноз 2019 меняется
    assert _gap(fr, _perturb(fr, open_), _closed_plus(EDGE)) == 0.0  # честная граница, собранная вручную, проходит


def test_multiplier_seeds_all_give_zero_on_open_pairs():
    fr = _synth()
    open_ = (fr["tp"] > EDGE).to_numpy()
    assert all(_gap(fr, _perturb(fr, open_, seed=s)) == 0.0 for s in range(4))
