"""st30 (К9-Л3): метрики в двух чтениях — известный ответ на синтетике (А ≠ Б ровно строкой конца декабря 2025), заполнение целей, отказы чтения; ряд K14 — числа HAR-J в чтении А."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_st30_helpers as H

from models_v2.gl3v.xgbtik import st26_metrika as MK, st30_kandidaty as K, st30_metrika as MT, st30_reestr as RE

SPEC = (1.3, 1.6, 2.5)  # r = rv / f: обычные строки, 2019, конец декабря 2025


def pkg_with(spec=None, **kw):
    return H.make_package({("S", 5): spec or SPEC}, **kw)


def test_fill_targets_known_answer_keeps_known_targets():
    d = H.rows_for(*SPEC, "full")
    new = pd.concat([H.new_targets(), pd.DataFrame({"ticker": ["AFLT"], "date": [pd.Timestamp(2019, 3, 1)], "tp": [pd.Timestamp(2019, 3, 2)], "rv": [99.0]})])  # заданная цель не перезаписывается
    out, got, left = RE.fill_targets(d, new)
    assert (got, left) == (17, 0) and out["rv"].notna().all() and (out["rv"] == 1.0).all()
    dec = out["date"] == pd.Timestamp(2025, 12, 30)
    assert (out.loc[dec, "tdate"] == H.DEC_TP).all()
    assert out.loc[~dec, ["rv", "tdate"]].equals(d.loc[~dec, ["rv", "tdate"]])


def test_fill_targets_reports_rows_left_empty():
    d = H.rows_for(*SPEC, "full")
    _, got, left = RE.fill_targets(d, H.new_targets().iloc[:10])
    assert (got, left) == (10, 7)


@pytest.mark.parametrize("form,k", [("exp", 1.0), ("T2c30", 1.0 / H.F2)])
def test_two_readings_equal_hand_count(form, k):
    pkg = pkg_with()
    rows = pkg.rows("S", 5, "full")
    m = MT.two_readings(pkg, "S", rows, [form])[form]
    e = H.expected(*(r * k for r in SPEC))
    for key in ("full_a", "full_b", "t19", "dev"):
        assert m[key] == pytest.approx(e[key], abs=1e-12), key
    assert m["full_a"] != pytest.approx(m["full_b"], abs=1e-6) and (m["n_a"], m["n_b"]) == (28 * 17, 27 * 17)  # А ≠ Б только строками конца декабря


def test_dev_window_equals_dev_of_full_window():
    pkg = pkg_with()
    d = MT.dev_only(pkg, "S", pkg.rows("S", 5, "dev"), ["exp"])["exp"]
    assert d == pytest.approx(H.expected(*SPEC)["dev"], abs=1e-12)
    assert d == pytest.approx(MT.two_readings(pkg, "S", pkg.rows("S", 5, "full"), ["exp"])["exp"]["dev"], abs=1e-12)
    assert (pkg.rows("S", 5, "dev")["tdate"] <= pd.Timestamp("2021-12-31")).all()  # в окне dev цель не позже 2021


def cands(pkg_stage="S", h=5):
    return [{"h": h, "stupen": pkg_stage, "rol": "vybor", "gruppa": "k", "konstr": "v100"}]


def test_preload_refuses_missing_form_nonfinite_and_missing_rows(monkeypatch):
    def only_exp(stage, rows):
        return {"exp": H.frames(stage, rows)["exp"]}

    def inf_form(stage, rows):
        fr = H.frames(stage, rows)
        fr["T2c30"]["f"] = np.inf
        return fr

    for fn, text in ((only_exp, "не определена"), (inf_form, "не конечен")):
        pkg = H.make_package({("S", 5): SPEC}, frames_fn=fn)
        pkg.stages["S"] = {"hs": (5,)}
        monkeypatch.setattr(RE, "PACKAGES", {"fake": pkg})
        with pytest.raises(K.Refusal, match=text):
            MT.preload(cands(), "full")
    pkg = H.make_package({("S", 5): SPEC})
    pkg.stages["S"], pkg.rows = {"hs": (5,)}, lambda s, h, w: None
    monkeypatch.setattr(RE, "PACKAGES", {"fake": pkg})
    with pytest.raises(K.Refusal, match="не прочитаны"):
        MT.preload(cands(), "dev")


def test_stage_forms_must_agree_across_horizons(monkeypatch):
    pkg = H.make_package()
    pkg.forms = lambda s, h: ("exp",) if h == 22 else ("exp", "T2c30")
    monkeypatch.setattr(RE, "PACKAGES", {"fake": pkg})
    with pytest.raises(K.Refusal, match="формы различаются"):
        MT.stage_forms([{"h": 5, "stupen": "T12_25kv100"}, {"h": 22, "stupen": "T12_25kv100"}])


def test_k14_series_reading_a_gives_published_numbers():
    if not (MK.K14_DIR / MK.k14_file(1)).exists():
        pytest.skip("копия HAR-J недоступна")
    for h, want in ((1, 0.482459), (5, 0.729579), (22, 0.901400)):
        assert MK.metrics_frame(RE.default_harj(h))["full_a"] == pytest.approx(want, abs=5e-7)
