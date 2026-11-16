"""W7/R (Ж-283, 5а): мутанты `wr_walk.py` из `W7/R/GATES.md` — копии файла в tmp_path с подложенной правкой (дерево не правится), проверки `c_*` из `test_s18_wr_ver.py`.
Каждый мутант обязан быть пойман хотя бы одной проверкой (AssertionError / SystemExit); честный код проходит их все (`test_s18_wr_ver.py::test_honest`). Выходы мутантов — только в tmp_path."""
from __future__ import annotations

import pytest

import test_s18_wr_ver as V

ID_VAR = 'ID, VAR = "W7-Q2L", "q2l"'
BUILD = "return Q.assemble(D, VAR, Q.walk(D, VAR, pool))"
BAD_K = 'np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv")'
SAME = "all(saved[c].to_numpy().tobytes() == again[c].to_numpy().tobytes() for c in again.columns)"
EXISTS = 'if f.exists():\n        raise SystemExit("%s уже есть'
SER, REQ, OVW, PART, BAD, RUNC, CHK, BITW, COLS = (V.c_series, V.c_require, V.c_no_overwrite, V.c_part, V.c_bad_frame, V.c_run_refuses_corrupt, V.c_check_ok_readonly, V.c_check_bitwise, V.c_check_columns)


def after_build(code: str) -> list:
    return [(BUILD, "df = Q.assemble(D, VAR, Q.walk(D, VAR, pool))\n    %s\n    return df" % code)]


MUT = {
    "m01_kvadraty_vklyucheny_wq2": ([(ID_VAR, 'ID, VAR = "W7-Q2L", "wq2"')], [V.c_ids, SER, V.c_check_ok_readonly]),
    "m02_lambda_Q_ne_inf_q2big": ([(ID_VAR, 'ID, VAR = "W7-Q2L", "q2big"')], [SER]),
    "m03_id_ryada_drugoj": ([(ID_VAR, 'ID, VAR = "W6-Q2", "q2l"')], [V.c_ids]),
    "m04_bez_require": ([('REG.require("R", ID)', "pass")], [REQ]),
    "m05_perezapis_sushchestvuyushchego": ([(EXISTS, 'if False:\n        raise SystemExit("%s уже есть')], [OVW]),
    "m06_zapis_mimo_part": ([('tmp = OUT / "_part" / (ID + ".tmp.parquet")', 'tmp = OUT / (ID + ".tmp.parquet")')], [PART]),
    "m07_zapis_srazu_v_vykhod": ([('tmp = OUT / "_part" / (ID + ".tmp.parquet")', "tmp = f"), ("tmp.replace(f)", "pass")], [PART]),
    "m08_sverka_ne_pobitnaya_F_allclose": ([(SAME, 'bool(np.allclose(saved["F"].to_numpy(), again["F"].to_numpy(), rtol=1e-9))')], [BITW]),
    "m09_sverka_tolko_F": ([("tobytes() for c in again.columns)", 'tobytes() for c in ("F",))')], [BITW]),
    "m10_sverka_bez_poryadka_kolonok": ([("list(saved.columns) == list(again.columns) and ", "")], [COLS]),
    "m11_check_pishet_fajl": ([("D, bad = _load(), []", 'D, bad = _load(), []\n    OUT.mkdir(parents=True, exist_ok=True)\n    (OUT / "check.log").write_text("x")')], [CHK]),
    "m12_check_pustoj_pul_snyat": ([("build(D, pool=lambda a: np.array([], int))", "build(D)")], [CHK]),
    "m13_podmena_d_v_build": (after_build('df["d"] = df["d"] + pd.Timedelta(days=1)'), [SER, CHK]),
    "m14_podmena_rv_v_build": (after_build('df["rv"] = df["rv"] * (1 + 1e-12)'), [SER, CHK]),
    "m15_podmena_t_plus_v_build": (after_build('df["t_plus"] = df["t_plus"] + pd.Timedelta(days=1)'), [SER, CHK]),
    "m16_F_otricatelnyj_v_build": (after_build('df.loc[df.index[-1], "F"] = -1.0'), [SER, CHK]),
    "m17_F_nan_v_build": (after_build('df.loc[df.index[10], "F"] = float("nan")'), [SER, CHK]),
    "m18_bad_frame_bez_rv": ([(BAD_K, 'np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus")')], [BAD, RUNC]),
    "m19_bad_frame_bez_d": ([(BAD_K, 'np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("t_plus", "rv")')], [BAD, RUNC]),
    "m20_bad_frame_bez_t_plus": ([(BAD_K, 'np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "rv")')], [BAD, RUNC]),
    "m21_bad_frame_rv_allclose": ([(BAD_K, '(np.allclose(df[k].to_numpy(), ref[k].to_numpy(), rtol=1e-9) if k == "rv" else np.array_equal(df[k].to_numpy(), ref[k].to_numpy())) for k in ("d", "t_plus", "rv")')], [BAD, RUNC]),
    "m22_bad_frame_bez_soobshcheniya": ([('bad.append("d, t_plus, rv ≠ rck побитно или не %d дат" % WFD.N_D)', "pass")], [BAD, RUNC]),
    "m23_F_nenulevoj_nestrogo": ([('(df["F"] > 0).all()', '(df["F"] >= 0).all()')], [BAD, RUNC]),
    "m24_bez_proverki_konechnosti": ([('np.isfinite(df["F"]).all() and ', "")], [BAD, RUNC]),
    "m25_run_bez_bad_frame": ([("bad = _bad_frame(df)", "bad = []")], [RUNC]),
}


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_mutant_caught(k, monkeypatch, tmp_path):
    edits, checks = MUT[k]
    m = V.load_mut(V.WRF, edits, tmp_path, "m")
    why = None
    for i, c in enumerate(checks):
        sub = tmp_path / ("c%d" % i)
        sub.mkdir()
        try:
            c(m, monkeypatch, sub)
        except (AssertionError, SystemExit) as e:
            why = "%s: %s" % (c.__name__, str(e)[:100])
            break
    print("ПОЙМАН", k, why)
    assert why, "мутант %s не пойман проверками %s" % (k, [c.__name__ for c in checks])
