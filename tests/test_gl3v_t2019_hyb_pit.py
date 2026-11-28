"""Р4-T2019H, гейт Y3: PIT шага 2019 гибрида — параметры D1 только по парам с t⁺ ≤ 2018-12-31; «закрыто + 1» ловится."""
import hashlib

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2019 import calc, hyb, spec
from models_v2.gl3v.t4c4 import t2019h

EDGE = pd.Timestamp("2018-12-31")


@pytest.fixture(scope="module", autouse=True)
def _real_registry_guard():
    before = hashlib.sha256(reestr.REESTR.read_bytes()).hexdigest()
    yield
    assert hashlib.sha256(reestr.REESTR.read_bytes()).hexdigest() == before, "тест листа T2019H изменил боевой REESTR.csv"


def _synth(n_tick: int = 3, start: str = "2017-01-02") -> pd.DataFrame:
    """Кадр пар h1: t⁺ — следующая сессия; y — логнормальная; прогноз базы с шумом; состояние xD — шум."""
    rng, days, parts = np.random.default_rng(7), pd.bdate_range(start, "2019-12-31"), []
    for k in range(n_tick):
        y = np.exp(rng.normal(-8.0, 0.3, len(days) - 1))
        parts.append(pd.DataFrame({"date": days[:-1], "ticker": f"T{k}", "tp": days[1:], "y": y, "lf0": np.log(y) + rng.normal(0, 0.2, len(y)),
                                   "xD": rng.normal(size=len(y))}))
    return pd.concat(parts).sort_values(["date", "ticker"]).reset_index(drop=True)


def _closed_plus(edge: pd.Timestamp):
    """Мутант: шаг 2019 обучается на парах с t⁺ ≤ edge (при edge > 2018-12-31 — незакрытые пары)."""
    def build(fr):
        sts = t2019h.steps(fr)
        return sts[:-1] + [sts[-1]._replace(train=fr.index[fr["tp"] <= edge].to_numpy())]
    return build


def test_honest_path_is_bitwise_pit_on_synthetic():
    fr = _synth()
    assert t2019h.pit_check(fr) == 0.0
    st = t2019h.steps(fr)[-1]
    assert fr["tp"].iloc[st.train].max() <= EDGE and (fr["date"].iloc[st.test].dt.year == 2019).all() and fr["date"].iloc[st.train].max() <= EDGE


def test_mutation_closed_plus_one_is_caught():
    fr = _synth()
    for edge in (pd.Timestamp("2019-01-02"), pd.Timestamp("2019-01-31"), pd.Timestamp("2019-06-30")):
        assert t2019h.pit_check(fr, _closed_plus(edge)) > 0.0, edge  # пара с t⁺ в 2019 в обучении меняет прогноз 2019
    assert t2019h.pit_check(fr, _closed_plus(EDGE)) == 0.0  # честная граница, собранная вручную, проходит


def test_future_pairs_do_not_change_forecast_values():
    """Подмена y пар, не закрытых к шагу 2019 (в т. ч. всех строк 2019), не меняет ни одного прогноза 2019 (абсолютная проверка значений)."""
    fr = _synth()
    base = t2019h.forecast(fr)
    alt = fr.assign(y=np.where(fr["tp"] > EDGE, 1e-3, fr["y"]))
    m = (fr["date"].dt.year == 2019).to_numpy()
    assert np.array_equal(t2019h.forecast(alt)[m], base[m])
    closed = fr.assign(y=np.where(fr["tp"] <= EDGE, fr["y"] * 1.5, fr["y"]))  # закрытые пары прогноз меняют — детектор не слепой
    assert not np.array_equal(t2019h.forecast(closed)[m], base[m])


def test_short_history_refuses_instead_of_silent_base():
    """Обучение < 252 сессий: D1 тихо вернул бы базу (гибрид ≡ L); расчёт обязан отказать."""
    fr = _synth(start="2018-09-03")
    assert t2019h.n_train_sessions(fr) < 252
    lframe = fr.rename(columns={"y": "rv"}).assign(f=np.exp(fr["lf0"]))[["date", "ticker", "rv", "f"]]
    with pytest.raises(RuntimeError, match="сессий"):
        t2019h.hybrid_frame(lframe, fr[["date", "ticker", "tp"]], fr[["date", "ticker", "xD"]])


def test_dates_after_2019_never_enter_frame():
    fr = _synth()
    lframe = fr.rename(columns={"y": "rv"}).assign(f=np.exp(fr["lf0"]))[["date", "ticker", "rv", "f"]]
    late = lframe.iloc[:3].assign(date=pd.Timestamp("2020-02-03"))
    got = t2019h.pair_frame(pd.concat([lframe, late]), fr[["date", "ticker", "tp"]], fr[["date", "ticker", "xD"]])
    assert got["date"].max() <= pd.Timestamp("2019-12-31") and len(got) == len(fr)


@pytest.fixture(scope="module")
def real():
    lu = hyb.l_unit(spec.all_units())
    _, fr = calc.unit_row(lu)
    tp, m10 = t2019h.load_inputs()
    return t2019h.pair_frame(fr[0], tp, m10), fr[0], tp, m10


def test_real_boundary_and_state_scope(real):
    pf, _, tp, m10 = real
    st = t2019h.steps(pf)[-1]
    assert pf["tp"].iloc[st.train].max() <= EDGE and pf["date"].iloc[st.train].max() <= EDGE
    assert (pf["date"].iloc[st.test].dt.year == 2019).all() and len(st.test) == 4284
    assert t2019h.n_train_sessions(pf) >= 252 and pf["date"].max() <= pd.Timestamp("2019-12-31") and m10["date"].max() <= pd.Timestamp("2019-12-31")
    assert t2019h.pit_check(pf) == 0.0
    assert t2019h.pit_check(pf, _closed_plus(pd.Timestamp("2019-01-31"))) > 0.0  # мутант «закрыто + 1» на реальных парах
