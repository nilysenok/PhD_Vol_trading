"""st29 (К9-Л2): формы ступеней круга 9. У q — одна форма G0 = exp(ŷ) как есть (без s²); у c и T26s_0 — прежние одиннадцать (`st14_forms.FORMS11`); `ocenka.FORMS` прежних ступеней не меняется
без явного `enable()`. Мутант «G0 применяет поправку на дисперсию» пойман."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import ocenka, otchet_metrika, otchet_popytki, otchet_tablicy, st14_forms, st29_forms as F


@pytest.fixture
def rows():
    rng = np.random.default_rng(3)
    n = 50
    return pd.DataFrame({"ticker": "AAA", "date": pd.bdate_range("2018-01-09", periods=n), "tdate": pd.bdate_range("2018-01-16", periods=n), "rv": np.exp(rng.normal(-8, 0.3, n)),
                         "y": rng.normal(-8, 0.3, n), "yhat": rng.normal(-8, 0.3, n), "s2_tr": 5.0, "s2_val": 7.0})


@pytest.fixture
def restore():
    mods = (ocenka, otchet_metrika, otchet_popytki, otchet_tablicy)
    saved = [(m, m.FORMS) for m in mods] + [(ocenka, "form_frames")]
    ff = ocenka.form_frames
    forms = [m.FORMS for m in mods]
    yield
    for m, v in zip(mods, forms):
        m.FORMS = v
    ocenka.form_frames = ff
    assert saved


def g0_ok(rows) -> bool:
    fr = F.form_frames("T26kq12_5", rows)["G0"]
    return bool(np.array_equal(fr["f"].to_numpy(), np.exp(rows["yhat"].to_numpy()))) and list(fr.columns) == ["date", "ticker", "rv", "f"]


def test_q_has_single_form_G0_equal_exp_yhat_ignoring_s2(rows):
    assert F.stage_forms("T26kq12_5") == F.stage_forms("T12_26kqv100") == F.stage_forms("T26kqu25") == ("G0",)
    assert set(F.form_frames("T12_26kq12", rows)) == {"G0"} and g0_ok(rows)
    r2 = rows.assign(s2_tr=0.0, s2_val=0.0)
    assert np.array_equal(F.form_frames("T26kq12_5", r2)["G0"]["f"], F.form_frames("T26kq12_5", rows)["G0"]["f"])  # s² на форму не влияет


def test_mutant_G0_with_variance_correction_is_caught(rows, monkeypatch):
    def with_s2(r):
        return pd.DataFrame({"date": r["date"], "ticker": r["ticker"], "rv": r["rv"], "f": np.exp(r["yhat"] + r["s2_tr"] / 2)})

    monkeypatch.setattr(F, "g0_frame", with_s2)
    assert not g0_ok(rows)


def test_c_and_zero_stages_keep_old_eleven_forms():
    assert F.stage_forms("T26kc12_5") == F.stage_forms("T12_26kcv100") == F.stage_forms("T26kcu25") == F.stage_forms("T26k_0") == tuple(st14_forms.FORMS11)
    assert len(st14_forms.FORMS11) == 11 and "G0" not in st14_forms.FORMS11
    with pytest.raises(KeyError):
        F.stage_forms("T25k12_5")  # ступень круга 8 — не круга 9


def test_prior_forms_unchanged_without_enable(rows):
    before = (tuple(ocenka.FORMS), tuple(otchet_metrika.FORMS))
    F.stage_forms("T26kq12_5")
    F.form_frames("T26kq12_5", rows)
    assert (tuple(ocenka.FORMS), tuple(otchet_metrika.FORMS)) == before and "G0" not in ocenka.FORMS


def test_enable_adds_G0_once_and_form_frames_returns_it(rows, restore):
    old = tuple(ocenka.FORMS)  # текущий набор процесса (без вызова st14_forms.enable: тест не меняет общие обёртки чтения)
    F.enable()
    F.enable()
    assert tuple(ocenka.FORMS) == old + ("G0",) and tuple(otchet_metrika.FORMS) == old + ("G0",)
    out = ocenka.form_frames(rows.assign(s2_v=1.0))
    assert np.array_equal(out["G0"]["f"].to_numpy(), np.exp(rows["yhat"].to_numpy())) and set(old) <= set(out)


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


def test_pair_readings_q_is_G0_only_and_dev_equals_independent_qlike():
    r = rows17()
    out = F.pair_readings("T26kq12_5", r)
    assert set(out) == {"G0"} and set(out["G0"]) == {"full_a", "full_b", "t19", "dev", "n_a", "n_b"}
    d = r[(r["date"].dt.year <= 2021) & (r["tdate"] <= pd.Timestamp("2021-12-31"))]
    per = []
    for _, g in d.groupby("ticker"):
        x = g["rv"] / np.exp(g["yhat"])
        per.append(float((x - np.log(x) - 1.0).mean()))
    assert abs(out["G0"]["dev"] - float(np.mean(per))) < 1e-12  # G0 = exp(ŷ) без s²; с поправкой на дисперсию число было бы другим
