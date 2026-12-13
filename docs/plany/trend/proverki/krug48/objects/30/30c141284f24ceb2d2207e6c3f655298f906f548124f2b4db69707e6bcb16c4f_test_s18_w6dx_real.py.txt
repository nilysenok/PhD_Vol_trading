"""W6_DX (Ж-283, 5а): реальные выходы `W6_DX/` против независимого пересчёта (`test_s18_w6dx_ver`) и против `FULL_TABLE` / `DAY_0224` / `EVAL_YEARS` (W6/Q). Только чтение боевых файлов; `--check` — на копии."""
from __future__ import annotations

import hashlib
import shutil

import numpy as np
import pandas as pd
import pytest

import test_s18_w6dx_ver as V
import test_s18_wr_ver as R
from models_v2.s18 import w6dx as WD

FILES = [V.DXD / (t + ".csv") for t in WD.TABS] + [V.DXD / "REPORT.md"]


def test_dx_table_19_rows_recomputed_with_bootstrap():
    df = V.csvx("DX_TABLE")
    assert len(df) == 19 and (df["series"].eq("W7-Q2L")).sum() == 5 and ((df["series"] == "W6-Q2") & (df["base"] == "W7-Q2L")).sum() == 1
    assert not V.cmp_table(df, boot=True)


def test_dx_day_dist_years_recomputed():
    assert not V.cmp_day(V.csvx("DX_DAY"))
    assert not V.cmp_dist(V.csvx("DX_DIST"))
    assert not V.cmp_years(V.csvx("DX_YEARS"))


def test_dx_vs_full_table_day_0224_eval_years_on_real_tables():
    t, dy, yr = V.csvx("DX_TABLE"), V.csvx("DX_DAY"), V.csvx("DX_YEARS")
    day = pd.read_csv(V.E.QD / "DAY_0224.csv", comment="#")
    assert not V.cmp_files(t, "FULL_TABLE", ["series", "base"], ["qlike_h", "qlike_b", "delta_pct"], ["p_dm", "p_boot", "p_adj", "lo90", "hi90"])
    assert not V.cmp_files(dy, "DAY_0224", ["series", "base"], ["delta_full_pct", "day_contrib_pp", "delta_wo_pct"], ["p_dm_wo", "p_boot_wo", "lo90_wo", "hi90_wo"])
    assert not V.cmp_files(yr, "EVAL_YEARS", ["series", "base", "kind", "period"], ["delta_pct", "q_series", "q_base", "contrib_pct", "delta_total_pct"], rename={"contrib_pp": "contrib_pct"})
    overlap = lambda d, keys: len(d.merge(pd.read_csv(V.E.QD / "FULL_TABLE.csv", comment="#")[keys], on=keys))  # noqa: E731
    assert overlap(t, ["series", "base"]) == 11 and len(day) >= 10, "сверка не пустая: 11 общих строк Q1/Q2 (6 + 5)"


CODE = hashlib.sha256(b"".join((V.ROOT / p).read_bytes() for p in WD.CODE)).hexdigest()
Q2L_IN = "W7/R/W7-Q2L.parquet=" + hashlib.sha256(V.Q2L.read_bytes()).hexdigest()


def head(f) -> str:
    return "\n".join(f.read_text(encoding="utf-8").splitlines()[:3])


@pytest.mark.parametrize("f", FILES[:4], ids=lambda f: f.name)
def test_csv_headers_status_time_code_and_input_hashes(f):
    txt = head(f)
    assert "DEVELOPMENT / HISTORICAL WALK-FORWARD" in txt and "не независимое подтверждение" in txt and "записано 2026-" in txt and "по часам машины" in txt
    assert CODE in txt and Q2L_IN in txt, "sha кода / ряда Q2L в шапке"


def test_report_header_has_time_and_code_sha_and_status_in_body():
    txt = head(V.DXD / "REPORT.md")
    assert "записано 2026-" in txt and "по часам машины" in txt and CODE in txt
    assert "DEVELOPMENT / HISTORICAL WALK-FORWARD" in (V.DXD / "REPORT.md").read_text(encoding="utf-8")


def test_report_header_has_input_hashes():
    """Дефект v1 (в шапке REPORT.md не было sha входов) исправлен автором в v2."""
    assert Q2L_IN in "\n".join((V.DXD / "REPORT.md").read_text(encoding="utf-8").splitlines()[:6])


def test_w7_saved_qlike_six_digits_equal_plan_and_q2l_ready():
    assert WD.q2l_ready()
    _, _, _, ls = V.own()
    saved = WD.C.wave_of("W7").saved
    assert saved and all(round(float(ls[n].mean()), 6) == q for n, _, q in saved if n in ls), "W7-SAVED: QLIKE 6 знаков"


def test_check_reads_only_on_copy_and_detects_tampering(monkeypatch, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    for f in FILES:
        shutil.copy(f, out / f.name)
    monkeypatch.setattr(WD, "OUT", out)
    monkeypatch.setattr(WD, "REPORT", out / "REPORT.md")
    before = R.snap(out, WD.REG.CKPT, WD.REG.TRIALS, V.DXD)
    assert WD.main(["--check"]) == 0 and R.snap(out, WD.REG.CKPT, WD.REG.TRIALS, V.DXD) == before
    p = out / "DX_TABLE.csv"
    p.write_text(p.read_text(encoding="utf-8").replace("0.138989145823", "0.138989145824", 1), encoding="utf-8")
    assert WD.main(["--check"]) == 1, "подмена числа в таблице не замечена"


@pytest.mark.parametrize("p", [f.name for f in FILES])
def test_outputs_nonempty_and_no_nan_in_counts(p):
    assert (V.DXD / p).stat().st_size > 500
    if p == "DX_DIST.csv":
        d = V.csvx("DX_DIST")
        assert (d[["wins", "losses", "ties"]].sum(axis=1) == d["n"]).all() and np.isfinite(d["delta_pct"]).all()
