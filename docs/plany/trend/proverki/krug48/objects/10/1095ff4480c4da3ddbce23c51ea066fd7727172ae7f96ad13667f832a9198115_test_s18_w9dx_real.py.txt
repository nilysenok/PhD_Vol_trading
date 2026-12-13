"""W9-DX, тестировщик DX-T: реальные выходы `docs/otchety/harj_struct/W9_DX/` (только чтение): независимый пересчёт DX_TABLE / DX_YEARS из сохранённых рядов (`w9dx.load`, без переобучения), сверка с `W9/MAIN/w9_main.csv`
и `W9/X/EVAL_STATS.csv` (12 значащих цифр), числа REPORT.md = числам CSV, пометки срезов, `--check` не пишет (sha каталога до/после), модули не обучают."""
from __future__ import annotations

import ast
import hashlib
import io

import numpy as np
import pandas as pd
import pytest

import test_s18_w9dx_doc as DT
import test_s18_w9dx_syn as SY
from models_v2.s18 import w6dx_out as IO
from models_v2.s18 import w9dx as W
from models_v2.s18 import w9dx_tab as TB

OUT, X = W.OUT, W.ROOT / "docs/otchety/harj_struct/W9/X/EVAL_STATS.csv"
U = TB.U
COLS = ("qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "p_boot", "day_pp", "delta_wo_pct", "p_dm_wo")


def disk(k: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(IO.file_body(OUT / (k + ".csv"))), dtype={"period": str})


@pytest.fixture(scope="module")
def real():
    L = W.load()
    return L, W.build(L)


def test_disk_files_equal_recomputation(real):
    L, out = real
    for k in W.TABS:
        assert IO.file_body(OUT / (k + ".csv")) == IO.body(out[k]), "%s на диске ≠ пересчёту из сохранённых рядов" % k
    assert IO.file_body(W.REPORT) == W.DOC.render(out, W.STATUS)
    assert L["recon_gap"] <= 1e-12 and L["act_n"] == int(L["act"].sum())


def test_dx_table_independent_recompute(real):
    L, _ = real
    t, tp, rv = disk("DX_TABLE").set_index("base"), pd.DatetimeIndex(L["tp"]), L["rv"]
    day, n = np.asarray(tp == SY.DAY), len(rv)
    assert day.sum() == 1 and n == 2198
    for b in TB.BASES:
        lh, lb, r = SY.own_ql(rv, L["F"][U]), SY.own_ql(rv, L["F"][b]), t.loc[b]
        w = ~day
        for c, v in (("qlike_h", lh.mean()), ("qlike_b", lb.mean()), ("delta_pct", SY.delta(lh, lb)), ("day_pp", 100 * (lh - lb)[day].sum() / n / lb.mean()), ("delta_wo_pct", SY.delta(lh[w], lb[w])),
                     ("p_dm", SY.own_p(lb, lh, 8)), ("p_dm_wo", SY.own_p(lb[w], lh[w], 8))):
            assert r[c] == pytest.approx(v, rel=1e-9, abs=1e-12), "%s против %s: %s" % (U, b, c)
        assert r["n"] == n and r["n_wo"] == n - 1 and r["lag_wo"] == 8 and np.sign(r["delta_pct"]) == np.sign(lh.mean() - lb.mean()) and r["delta_pct"] < 0


def test_dx_years_independent_and_identity(real):
    L, _ = real
    y, tp, rv = disk("DX_YEARS"), pd.DatetimeIndex(L["tp"]), L["rv"]
    yr, n = tp.year, len(rv)
    masks = {str(k): yr == k for k in range(2018, 2026)} | {"2026_до_27.02": (yr == 2026) & (tp <= SY.ARCH), "2026_F": tp > SY.ARCH}
    for b in TB.BASES:
        lh, lb, s = SY.own_ql(rv, L["F"][U]), SY.own_ql(rv, L["F"][b]), y[(y["base"] == b)]
        assert s[s["kind"] == "period"]["contrib_pp"].sum() == pytest.approx(SY.delta(lh, lb), abs=1e-9), "Σ c_y = Δ, %s" % b
        for p, m in masks.items():
            c = s[(s["kind"] == "period") & (s["period"] == p)]["contrib_pp"].iloc[0]
            assert c == pytest.approx(100 * (lh[m] - lb[m]).sum() / (n * lb.mean()), rel=1e-9, abs=1e-12), "c_%s, %s" % (p, b)
            if b in ("S-RCK", "K2", "K3"):
                pp = s[(s["kind"] == "period") & (s["period"] == p)]["p_dm_period"].iloc[0]
                assert pp == pytest.approx(SY.own_p(lb[m], lh[m], SY.own_lag(int(m.sum()))), rel=1e-8, abs=1e-12, nan_ok=True), "p DM периода %s, %s" % (p, b)


def test_rows_equal_w9_main_and_eval_stats():
    t, y, ref = disk("DX_TABLE").set_index("base"), disk("DX_YEARS"), pd.read_csv(W.MAIN_CSV)
    ref = ref[(ref["series"] == U) & ref["base"].isin(TB.BASES)].set_index("base")
    assert set(ref.index) == set(TB.BASES)
    for b, f in ref.iterrows():
        assert not [c for c in COLS if not IO.same(t.at[b, c], float("%.12g" % f[c]))], "%s: строка DX_TABLE ≠ w9_main.csv до 12 цифр" % b
        yy = y[(y["base"] == b) & y["period"].isin([str(k) for k in range(2020, 2027)]) & y["kind"].isin(["period", "year_2026"])].set_index("period")
        for k in range(2020, 2027):
            assert yy.at[str(k), "contrib_pp"] == pytest.approx(f["c%d" % k], rel=1e-9, abs=1e-12) and yy.at[str(k), "delta_pct"] == pytest.approx(f["d%d" % k], rel=1e-9, abs=1e-12), "год %d, %s" % (k, b)
    ev = pd.read_csv(X, comment="#")
    ev = ev[(ev["kind"] == "main") & (ev["series"] == U) & ev["base"].isin(["S-RCK", "K2", "K3"])].set_index("base")
    assert len(ev) == 3
    for b, f in ev.iterrows():
        assert not [c for c in ("qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_boot", "p_dm") if not IO.same(t.at[b, c], f[c])], "%s ≠ EVAL_STATS.csv" % b


def test_shape_se_nw_independent(real):
    L, out = real
    act = L["act"]
    r = np.where(act, np.log(L["rv"] / L["F"][U]), np.nan)
    sh = disk("DX_SHAPE")
    assert np.isfinite(sh["se_nw"]).all() and (sh["se_nw"] > 0).all(), "SE NW должен быть конечным (предупреждения matmul не портят результат)"
    x = L["z"][:, 0]
    g = TB.retro_group(x, 3)
    for i in (1, 2, 3):
        s, row = (g == i) & act, sh[(sh["variable"] == "z̃1") & sh["mode"].str.startswith("ретро") & (sh["group"] == i)].iloc[0]
        assert row["se_nw"] == pytest.approx(SY.own_se(r, s, 8), rel=1e-8) and row["mean_r"] == pytest.approx(r[s].mean(), rel=1e-9)


def test_report_numbers_equal_csv_and_substitution_caught(real):
    _, out = real
    rep = IO.file_body(W.REPORT)
    DT.chk_report(rep, out)
    t = disk("DX_TABLE")
    x = "%.6g" % t.at[0, "delta_pct"]
    assert x in rep
    with pytest.raises(AssertionError):
        DT.chk_report(rep.replace("| %s |" % x, "| %.6g |" % (float(x) * 0.9), 1), out)


def test_notes_headers_and_hashes():
    for k in W.TABS:
        head = "".join(ln for ln in (OUT / (k + ".csv")).read_text(encoding="utf-8").splitlines(keepends=True) if ln.startswith("#"))
        assert (TB.NOTE in head) == (k in W.SLICE), "%s: пометка «%s» только у срезовых таблиц" % (k, TB.NOTE)
        assert W.STATUS in head and "код sha256" in head and "входы sha256" in head
        for p in W.P.values():
            f = W.H / p
            assert "%s=%s" % (f.relative_to(W.ROOT), IO.sha(f)) in head, "sha входа %s в шапке %s устарел" % (p, k)
    assert set(W.SLICE) == {"DX_NORM", "DX_NORM_TER", "DX_SHAPE", "DX_CLIP", "DX_CLIPQ", "DX_STATE"}
    head = "".join(ln for ln in W.REPORT.read_text(encoding="utf-8").splitlines() if ln.startswith("<!--"))
    assert TB.NOTE in head and W.STATUS in head
    n = hashlib.sha256(b"".join((W.ROOT / p).read_bytes() for p in W.CODE)).hexdigest()
    assert n in (OUT / "DX_TABLE.csv").read_text(encoding="utf-8").splitlines()[1], "sha кода в шапке ≠ текущему коду (выходы записаны другой версией кода)"


def test_pit_and_retro_columns_in_shape_and_norm(real):
    _, out = real
    sh = out["DX_SHAPE"]
    assert set(sh["mode"]) == {"PIT (≤ d)", "ретроспективно, разведка"}
    assert (sh[sh["mode"].str.startswith("PIT")]["group"] == 0).any() and not (sh[sh["mode"].str.startswith("ретро")]["group"] == 0).any()
    assert out["DX_NORM_TER"]["by"].str.contains("ретроспективно").iloc[0]
    assert "PIT" in " ".join(out["DX_STATE"]["state"]) and not out["DX_STATE"]["state"].str.contains("ретро").any()


def test_check_only_reads(capsys):
    def snap():
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.glob("*"))}
    before = snap()
    rc = W.main(["--check"])
    txt = capsys.readouterr().out
    assert snap() == before and rc == 0 and "G10 ok" in txt and "check: ok" in txt and "G9 ok" in txt


def test_modules_do_not_train_or_walk():
    bad = {"walk", "walk_variant", "fit_month", "fit_point", "fit_ln", "fit_c", "admit", "run", "train", "fit"}
    for f in ("w9dx", "w9dx_tab", "w9dx_doc"):
        tree = ast.parse((W.ROOT / "models_v2/s18" / (f + ".py")).read_text(encoding="utf-8"))
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert not names & bad, "%s вызывает обучение/проход: %s" % (f, names & bad)
