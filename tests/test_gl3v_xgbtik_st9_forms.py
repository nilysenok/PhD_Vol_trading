"""xgbtik st9: формы Т2с = exp(ŷ + c·s²-обуч), c = 0,30 / 0,35 / 0,40 — известный ответ; обобщённая функция при c = 0,25 и 0,50 побитно даёт Т2п и Т2а
(синтетика и ячейки реальной ступени, окно dev); восемь форм в dev-оценке; прежние формы и значения не меняются; мутанты: c перепутаны (0,30 ↔ 0,40),
s²-вал вместо s²-обуч, c применён к s вместо s²."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_otchet_helpers as O

from models_v2.gl3v.xgbtik import consts, ocenka as O0, otchet_metrika as M0, otchet_popytki as P0, otchet_tablicy, st9_forms, st9_ocenka

ROWS = pd.DataFrame({"date": pd.to_datetime(["2018-03-01", "2018-03-02", "2018-03-05"]), "ticker": "SBER", "rv": [1.0, 2.0, 0.5],
                     "yhat": [0.3, -0.2, 0.7], "s2_tr": [0.8, 0.4, 0.1], "s2_val": [0.2, 0.6, 0.9]})
C = {"T2c30": 0.30, "T2c35": 0.35, "T2c40": 0.40}


@pytest.fixture
def eight(monkeypatch):
    """Восемь форм включены на время теста; формы, обёртки ocenka и словарь ступеней возвращаются как были (прочие тесты остаются на своих формах)."""
    for m in (O0, M0, P0, otchet_tablicy):
        monkeypatch.setattr(m, "FORMS", m.FORMS)
    monkeypatch.setattr(O0, "read_stage", O0.read_stage)
    monkeypatch.setattr(O0, "form_frames", O0.form_frames)
    st9_forms.enable()


@pytest.fixture
def stages(eight):
    """Ступени st2–st8 зарегистрированы (словари процесса возвращаются как были); восемь форм — после register, он сбрасывает список."""
    from models_v2.gl3v.xgbtik import otchet_vybor, st8_stages
    snap, kinds = dict(consts.STAGES), dict(otchet_vybor.N_BY_KIND)
    st8_stages.register()
    st9_forms.enable()
    yield
    consts.STAGES.clear()
    consts.STAGES.update(snap)
    otchet_vybor.N_BY_KIND.clear()
    otchet_vybor.N_BY_KIND.update(kinds)


def want(c):
    return [math.exp(y + c * s) for y, s in zip(ROWS["yhat"], ROWS["s2_tr"])]


def test_forms8_order_and_default_unchanged(eight):
    assert st9_forms.FORMS8 == ("exp", "T2a", "T2b", "T2p", "T2v", "T2c30", "T2c35", "T2c40")
    assert O0.FORMS == M0.FORMS == P0.FORMS == st9_forms.FORMS8
    fr = O0.form_frames(ROWS)  # s2_v в строках нет: T2v не строится, остальные — по порядку FORMS
    assert list(fr) == [f for f in st9_forms.FORMS8 if f != "T2v"]
    st9_forms.enable()  # повторное включение не плодит обёртки и не меняет результат
    assert list(O0.form_frames(ROWS)) == list(fr)


def test_default_forms_without_enable():
    assert "T2c30" not in O0.FORMS and "T2c30" not in O0.form_frames(ROWS)


def test_known_answer(eight):
    fr = O0.form_frames(ROWS)
    for name, c in C.items():
        assert list(fr[name]["f"]) == pytest.approx(want(c), rel=1e-12)
    assert want(0.30)[0] != pytest.approx(want(0.40)[0]) and want(0.35)[0] != pytest.approx(math.exp(0.3 + 0.35 * 0.2))  # не s²-вал
    assert list(fr["T2a"]["f"]) == pytest.approx(want(0.5), rel=1e-12) and list(fr["T2p"]["f"]) == pytest.approx(want(0.25), rel=1e-12)


def test_identity_with_t2p_and_t2a_bitwise_synthetic(eight):
    rng = np.random.default_rng(7)
    n = 5000
    rows = pd.DataFrame({"date": pd.bdate_range("2017-01-02", periods=n), "ticker": "X", "rv": rng.lognormal(size=n),
                         "yhat": rng.normal(0, 1, n), "s2_tr": rng.uniform(0, 2, n), "s2_val": rng.uniform(0, 2, n)})
    fr = O0.form_frames(rows)
    for name, c in (("T2p", 0.25), ("T2a", 0.50)):
        assert np.array_equal(st9_forms.shifted(rows, c)["f"].to_numpy(), fr[name]["f"].to_numpy())


REAL = consts.CELLS / "T12_13_a" / "SBER_h1_2021.parquet"


@pytest.mark.skipif(not REAL.exists(), reason="ячеек реальной ступени нет")
def test_identity_on_real_stage_dev_window(stages):
    """Тождество на реальной ступени (окно dev: якоря 2017–2021, цель t⁺ ≤ 31.12.2021; данных ≥ 2022 не читает)."""
    for stage in ("T12_13_a", "T6_13_a"):
        rows = O0.read_stage(stage, 1, O0.DEV["years"], O0.DEV["tmax"], strict=False)
        assert rows is not None and len(rows) > 10000 and rows["date"].max() <= pd.Timestamp("2021-12-31")
        fr = O0.form_frames(rows)
        for name, c in (("T2p", 0.25), ("T2a", 0.50)):
            assert np.array_equal(st9_forms.shifted(rows, c)["f"].to_numpy(), fr[name]["f"].to_numpy()), (stage, name)
        for name, c in C.items():
            assert np.array_equal(fr[name]["f"].to_numpy(), np.clip(np.exp(rows["yhat"] + c * rows["s2_tr"]), consts.EPS, None).to_numpy())
        assert not np.array_equal(fr["T2c30"]["f"].to_numpy(), fr["T2c40"]["f"].to_numpy())


def test_dev_eight_forms_known_answer_and_old_forms_unchanged(tmp_path, eight, monkeypatch):
    """Dev-оценка st9: М17 форм Т2с — независимым перебором (сдвиг c·s²-обуч); значения прежних форм — те же, что без Т2с."""
    for name, c in C.items():
        monkeypatch.setitem(O.SHIFT, name, c * O.S2TR)
    O.make_stage(tmp_path, "T1")  # остатков Т2в у T1 нет: ступень не пропускается, T2v без строк
    res8 = {(h, f, m): v for _, h, f, m, v in st9_ocenka.evaluate(["T1"], tmp_path)}
    assert {f for _, f, _ in res8} == {f for f in st9_forms.FORMS8 if f != "T2v"} and O0.FORMS == st9_forms.FORMS8  # список форм возвращён
    for h in (1, 5, 22):
        for name in C:
            assert abs(res8[(h, name, "M17")] - O.m17(O.brute(1.0, name, "dev"))) < 1e-12
        m = M0.pair_metrics(M0.read_rows("T1", h, tmp_path, strict=False))  # отчёт круга: те же формы на full и 2019
        for name in C:
            assert abs(m[name]["dev"] - res8[(h, name, "M17")]) < 1e-12
            assert abs(m[name]["full"] - O.m17(O.brute(1.0, name, "full"))) < 1e-12
            assert abs(m[name]["t19"] - O.m17(O.brute(1.0, name, "2019"))) < 1e-12
    O0.FORMS = ("exp", "T2a", "T2b", "T2p")
    res4 = {(h, f, m): v for h in (1, 5, 22)
            for f, m, v in O0.metrics(O0.read_stage("T1", h, O0.DEV["years"], O0.DEV["tmax"], tmp_path, strict=False), O0.DEV)}
    assert all(res4[k] == res8[k] for k in res4) and len(res4) < len(res8)  # прежние формы — те же значения


def test_st9_ocenka_writes_eight_forms(tmp_path, eight, monkeypatch, capsys):
    O.make_stage(tmp_path, "T1")
    real_evaluate = st9_ocenka.evaluate  # root=CELLS в сигнатуре вычислен при импорте: подмена атрибута CELLS модуля его не меняет — подменяем сам evaluate
    monkeypatch.setattr(st9_ocenka, "evaluate", lambda stages, root=tmp_path: real_evaluate(stages, root))
    monkeypatch.setattr(st9_ocenka, "DOC", tmp_path)
    monkeypatch.setitem(consts.STAGES, "T1", consts.STAGES["T1"])
    st9_ocenka.main(["--stupen", "T1"])
    got = pd.read_csv(tmp_path / "OCENKA_dev_8form_T1.csv")
    assert {"T2c30", "T2c35", "T2c40"} <= set(got["forma"]) and set(got["metrika"]) >= {"M17", "D1", "M16_bez_IRAO"}
    assert not any(str(m).endswith("2019") for m in got["metrika"]) and "god_2019" not in set(got["metrika"])  # 2019 в dev не выдаётся
    assert st9_ocenka.out_path(None).name == "OCENKA_dev_8form.csv"


def build(tmp_path, old, new):
    """Результат m17 dev формы T2c35 на синтетике в копии модуля с одной заменой."""
    pkg = H.mutant(tmp_path, "st9_forms.py", old, new)
    mod = H.mod(pkg, "st9_forms")
    return {n: list(mod.shifted(ROWS, c)["f"]) for n, c in mod.C.items()}


@pytest.mark.parametrize("old,new", [('C = {"T2c30": 0.30, "T2c35": 0.35, "T2c40": 0.40}', 'C = {"T2c30": 0.40, "T2c35": 0.35, "T2c40": 0.30}'),  # c перепутаны
                                     ('c * rows["s2_tr"]', 'c * rows["s2_val"]'),  # s²-вал вместо s²-обуч
                                     ('c * rows["s2_tr"]', 'c * np.sqrt(rows["s2_tr"])')])  # c применён к s, а не к s²
def test_mutants_caught(tmp_path, old, new):
    ok = {n: want(c) for n, c in C.items()}
    got = build(tmp_path, old, new)
    assert any(not np.allclose(got[n], ok[n], rtol=1e-12) for n in C)


def test_mutant_enable_forms_swapped_caught(tmp_path):
    """Перепутанные c видны и через enable(): form_frames копии даёт для T2c30 прогноз c = 0,40."""
    pkg = H.mutant(tmp_path, "st9_forms.py", 'C = {"T2c30": 0.30, "T2c35": 0.35, "T2c40": 0.40}', 'C = {"T2c30": 0.40, "T2c35": 0.35, "T2c40": 0.30}')
    oc, sf = H.mod(pkg, "ocenka"), H.mod(pkg, "st9_forms")
    sf.enable()
    try:
        assert list(oc.form_frames(ROWS)["T2c30"]["f"]) != pytest.approx(want(0.30), rel=1e-12)
    finally:
        oc.FORMS = ("exp", "T2a", "T2b")
