"""xgbtik st3: форма «Т2п» = exp(ŷ + s²-обуч/4) — известный ответ, четыре формы в dev-оценке и отчёте круга, прежние формы не меняются,
пара (ступень, Т2п) — новая попытка; мутанты: s²/2 вместо s²/4, s²-вал вместо s²-обуч."""
from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_ocenka as OC
import test_gl3v_xgbtik_otchet_helpers as O

from models_v2.gl3v.xgbtik import ocenka as O0
from models_v2.gl3v.xgbtik import otchet_metrika as M0
from models_v2.gl3v.xgbtik import otchet_popytki as P0
from models_v2.gl3v.xgbtik import st3_forms


@pytest.fixture
def four():
    """Включает четыре формы в процессе теста и возвращает прежние значения (прочие тесты остаются на трёх)."""
    from models_v2.gl3v.xgbtik import otchet_tablicy
    mods = (O0, M0, P0, otchet_tablicy)
    old = [m.FORMS for m in mods]
    st3_forms.enable()
    yield
    for m, f in zip(mods, old):
        m.FORMS = f


ROWS = pd.DataFrame({"date": pd.to_datetime(["2018-03-01", "2018-03-02"]), "ticker": "SBER", "rv": [1.0, 2.0],
                     "yhat": [0.3, -0.2], "s2_tr": [0.8, 0.4], "s2_val": [0.2, 0.6]})


def known(o):
    fr = o.form_frames(ROWS)
    assert list(fr) == list(o.FORMS)
    return fr


def test_default_is_three_forms_and_enable_adds_t2p(four):
    assert st3_forms.FORMS4 == ("exp", "T2a", "T2b", "T2p")
    assert set(known(O0)) == {"exp", "T2a", "T2b", "T2p"}


def test_default_forms_unchanged():
    assert O0.FORMS == ("exp", "T2a", "T2b") and set(O0.form_frames(ROWS)) == {"exp", "T2a", "T2b"}


def test_t2p_known_answer(four):
    fr = known(O0)
    for i in (0, 1):
        y, s, v = ROWS["yhat"][i], ROWS["s2_tr"][i], ROWS["s2_val"][i]
        assert fr["T2p"]["f"][i] == pytest.approx(math.exp(y + s / 4), rel=1e-12)
        assert fr["exp"]["f"][i] == pytest.approx(math.exp(y)) and fr["T2a"]["f"][i] == pytest.approx(math.exp(y + s / 2))
        assert fr["T2b"]["f"][i] == pytest.approx(math.exp(y + v / 2))
    assert fr["T2p"]["f"][0] != pytest.approx(math.exp(0.3 + 0.8 / 2)) and fr["T2p"]["f"][0] != pytest.approx(math.exp(0.3 + 0.2 / 4))


@pytest.mark.parametrize("old,new", [('("T2p", rows["s2_tr"] / 4)', '("T2p", rows["s2_tr"] / 2)'),  # поправка вдвое больше
                                     ('("T2p", rows["s2_tr"] / 4)', '("T2p", rows["s2_val"] / 4)')])  # s²-вал вместо s²-обуч
def test_t2p_mutants_caught(tmp_path, old, new):
    mod = H.mod(H.mutant(tmp_path, "ocenka.py", old, new), "ocenka")
    mod.FORMS = st3_forms.FORMS4
    f = mod.form_frames(ROWS)["T2p"]["f"]
    assert not np.allclose(f, [math.exp(0.3 + 0.8 / 4), math.exp(-0.2 + 0.4 / 4)], rtol=1e-12)


def test_dev_four_forms_known_answer_and_old_forms_unchanged(tmp_path, four):
    """Dev-оценка: М17 Т2п — перебором (сдвиг S2TR/4); значения exp/T2a/T2b — те же, что при трёх формах."""
    OC.make(tmp_path)
    res4 = {(f, m): v for _, _, f, m, v in O0.evaluate(O0.DEV, ["T1"], tmp_path)}
    e = OC.expected(OC.S2TR / 4)
    per = {t: [q for tt, _, q in e if tt == t] for t in OC.TICKERS}
    assert abs(res4[("T2p", "M17")] - sum(sum(v) / len(v) for v in per.values()) / 17) < 1e-12
    assert res4[("T2p", "M17")] != res4[("T2a", "M17")] != res4[("exp", "M17")]
    O0.FORMS = ("exp", "T2a", "T2b")  # прежний набор; фикстура вернёт исходное значение
    res3 = {(f, m): v for _, _, f, m, v in O0.evaluate(O0.DEV, ["T1"], tmp_path)}
    assert all(res3[k] == res4[k] for k in res3) and len(res3) < len(res4) and not any(k[0] == "T2p" for k in res3)


def test_report_metrics_only_opened_forms_and_old_values_equal(tmp_path, four, monkeypatch):
    """Отчёт круга: при открытых exp/T2a/T2b метрики Т2п не считаются, значения прежних форм — те же, что при четырёх; Т2п = перебор."""
    monkeypatch.setitem(O.SHIFT, "T2p", O.S2TR / 4)
    O.make_stage(tmp_path, "T1")
    only3 = M0.evaluate(["T1"], tmp_path, lambda *_: None, {"T1": ["exp", "T2a", "T2b"]})
    all4 = M0.evaluate(["T1"], tmp_path, lambda *_: None)
    assert {k[1] for k in only3} == {"exp", "T2a", "T2b"} and {k[1] for k in all4} == {"exp", "T2a", "T2b", "T2p"}
    for k, by_h in only3.items():
        for h in (1, 5, 22):
            for name in ("dev", "full", "d1", "t19", "m16_full", "m16_t19"):
                assert by_h[h][name] == all4[k][h][name], (k, h, name)
    for h in (1, 5, 22):
        m = all4[("T1", "T2p")][h]
        assert abs(m["full"] - O.m17(O.brute(1.0, "T2p", "full"))) < 1e-12 and abs(m["dev"] - O.m17(O.brute(1.0, "T2p", "dev"))) < 1e-12
        assert abs(m["t19"] - O.m17(O.brute(1.0, "T2p", "2019"))) < 1e-12


def ctx_for(tmp_path):
    return P0.Ctx(cells=tmp_path / "cells", doc=tmp_path, now=lambda: datetime(2026, 12, 5, 10, 0, 0), shas=lambda: ("sin", "kod"))


def test_t2p_is_new_attempt_old_forms_are_repeats(tmp_path, four):
    ctx = ctx_for(tmp_path)
    old = [{"popytka": i + 1, "krug": 1, "stupen": "T1", "forma": f, "data_vremya": "04.12.2026 15:00:00", "okna_otkryty": P0.OPENED,
            "sha_vhodov": "a", "sha_koda": "b", "reshenie_vladeltsa": "да 04.12.2026"} for i, f in enumerate(("exp", "T2a", "T2b"))]
    P0.append_rows(ctx.popytki, P0.POPYTKI_HEAD, old)
    before = ctx.popytki.read_text(encoding="utf-8")
    new, rep = P0.register(ctx, ["T1", "T3a"], 2, "да, 05.12.2026")
    assert [(r["stupen"], r["forma"], r["popytka"]) for r in new] == [("T1", "T2p", 4), ("T3a", "exp", 5), ("T3a", "T2a", 6),
                                                                      ("T3a", "T2b", 7), ("T3a", "T2p", 8)]
    assert [(r["stupen"], r["forma"]) for r in rep] == [("T1", "exp"), ("T1", "T2a"), ("T1", "T2b")]  # повторные просмотры, не попытки
    assert ctx.popytki.read_text(encoding="utf-8").startswith(before)  # файл только дополняется


def test_default_register_has_no_t2p(tmp_path):
    ctx = ctx_for(tmp_path)
    new, _ = P0.register(ctx, ["T1"], 1, "да, 05.12.2026")
    assert [r["forma"] for r in new] == ["exp", "T2a", "T2b"]
