"""st32 (К10-Л2): формы ступеней круга 10 — прежние одиннадцать (`st14_forms.FORMS11`), как у связи c круга 9; кадры форм и метрики пары в двух чтениях (API для обёртки отчёта).
Известный ответ: форма exp = exp(ŷ) как есть (clip снизу EPS), совпадает со столбцом `f` при s² = 0; метрика dev формы exp равна независимому QLIKE. Мутант: ступень не круга 10 не принимается."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_gl3v_xgbtik_st32_helpers import reg  # noqa: F401  (фикстура reg)

from models_v2.gl3v.xgbtik import ocenka, otchet_metrika, otchet_popytki, otchet_tablicy, st14_forms, st32_forms as F


@pytest.fixture
def restore():
    mods = (ocenka, otchet_metrika, otchet_popytki, otchet_tablicy)
    forms, ff = [m.FORMS for m in mods], ocenka.form_frames
    yield
    for m, v in zip(mods, forms):
        m.FORMS = v
    ocenka.form_frames = ff


def rows17(n_days: int = 2400) -> pd.DataFrame:
    """17 бумаг × рабочие дни 2017–2025: RV цели > 0, ŷ = ln RV + шум; tdate = дата + 7 дней; s² не нулевые."""
    from models_v2.gl3v.common import data
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2017-01-02", periods=n_days)
    parts = []
    for k, t in enumerate(data.TICKERS):
        rv = np.exp(rng.normal(-8, 0.4, len(days)))
        parts.append(pd.DataFrame({"ticker": t, "date": days, "tdate": days + pd.Timedelta(days=7), "rv": rv, "y": np.log(rv), "yhat": np.log(rv) + rng.normal(0.1 * k / 17, 0.3, len(days)),
                                   "s2_tr": 0.2, "s2_val": 0.3}))
    return pd.concat(parts, ignore_index=True)


def test_all_stages_of_round10_have_old_eleven_forms(reg):
    for st in ("T27lp62g_0", "T27lp62g12_5", "T12_27lp62g12", "T12_27stv100", "T27stu25"):
        assert F.stage_forms(st) == tuple(st14_forms.FORMS11)
    assert len(st14_forms.FORMS11) == 11
    with pytest.raises(KeyError):
        F.stage_forms("T26kq12_5")  # ступень круга 9 — не круга 10


def test_form_exp_is_exp_yhat_and_dev_equals_independent_qlike(reg, restore):
    r = rows17().assign(s2_v=0.25)  # s2_v (остатки валидации) добавляет читатель ячеек `read_stage` / `read_rows_a`
    fr = F.form_frames("T27lp62g_0", r)
    assert set(fr) >= {"exp"} and np.array_equal(fr["exp"]["f"].to_numpy(), np.exp(r["yhat"].to_numpy())) and list(fr["exp"].columns) == ["date", "ticker", "rv", "f"]
    out = F.pair_readings("T27lp62g_0", r)
    assert set(out) == set(st14_forms.FORMS11) and set(out["exp"]) == {"full_a", "full_b", "t19", "dev", "n_a", "n_b"}
    d = r[(r["date"].dt.year <= 2021) & (r["tdate"] <= pd.Timestamp("2021-12-31"))]
    per = []
    for _, g in d.groupby("ticker"):
        x = g["rv"] / np.exp(g["yhat"])
        per.append(float((x - np.log(x) - 1.0).mean()))
    assert abs(out["exp"]["dev"] - float(np.mean(per))) < 1e-12
