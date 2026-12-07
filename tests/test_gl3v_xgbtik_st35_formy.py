"""st35 (К11-Л2): формы ступеней круга 11 — прежние одиннадцать (`st14_forms.FORMS11`); кадры форм и метрики пары в двух чтениях (API для обёртки отчёта К11-Л3).
Известный ответ: форма exp = exp(ŷ) как есть, метрика dev формы exp равна независимому QLIKE. Мутант: ступень не круга 11 не принимается. В журнале листа есть раздел «API»."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_gl3v_xgbtik_st32_formy import restore, rows17  # noqa: F401  (фикстура restore, синтетические строки 17 бумаг)
from test_gl3v_xgbtik_st35_helpers import reg  # noqa: F401  (фикстура reg)

from models_v2.gl3v.xgbtik import consts, st14_forms, st35_forms as F

ZHURNAL = consts.DOC / "krug_11" / "ZHURNAL_L2.md"


def test_all_stages_of_round11_have_old_eleven_forms(reg):
    for st in ("T28lpc62g_0", "T28lpc62gbt_5", "T12_28lpc62gvt", "T28lpc62gv50", "T28stb25", "T28lpceg_0"):
        assert F.stage_forms(st) == tuple(st14_forms.FORMS11)
    assert len(st14_forms.FORMS11) == 11
    for other in ("T27lp62g_0", "T26kq12_5", "T12_27stv100"):
        with pytest.raises(KeyError):
            F.stage_forms(other)  # ступени кругов 9 и 10 — не круга 11
        with pytest.raises(KeyError):
            F.pair_readings(other, pd.DataFrame())


def test_form_exp_is_exp_yhat_and_dev_equals_independent_qlike(reg, restore):  # noqa: F811
    r = rows17().assign(s2_v=0.25)  # s2_v добавляет читатель ячеек `read_stage` / `read_rows_a`
    fr = F.form_frames("T28lpc62gv25", r)
    assert set(fr) >= {"exp"} and np.array_equal(fr["exp"]["f"].to_numpy(), np.exp(r["yhat"].to_numpy())) and list(fr["exp"].columns) == ["date", "ticker", "rv", "f"]
    out = F.pair_readings("T28lpc62gv25", r)
    assert set(out) == set(st14_forms.FORMS11) and set(out["exp"]) == {"full_a", "full_b", "t19", "dev", "n_a", "n_b"}
    d = r[(r["date"].dt.year <= 2021) & (r["tdate"] <= pd.Timestamp("2021-12-31"))]
    per = []
    for _, g in d.groupby("ticker"):
        x = g["rv"] / np.exp(g["yhat"])
        per.append(float((x - np.log(x) - 1.0).mean()))
    assert abs(out["exp"]["dev"] - float(np.mean(per))) < 1e-12


def test_journal_has_api_section():
    text = ZHURNAL.read_text(encoding="utf-8")
    assert "## API для обёртки отчёта" in text and all(k in text for k in ("register()", "stage_forms", "form_frames", "pair_readings", "T28ov{u}", "T28ob{u}", "T28o_0"))
