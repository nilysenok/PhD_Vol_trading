"""Тестировщик HT, G7: реальные выходы `DRE/DRE_HIST*` против независимых источников (EVAL_TABLE, EVAL_YEARS, W15_MAIN, QLIKE из parquet) и `--check` (rc 0, снимок до/после равен).
Только чтение; в боевое ничего не пишется (класс № 204 г: сверка снимком, не отсутствием файлов). Под мутантами (`DREHT_MUT_DIR`) пропускаются — они проверяют код в копиях."""
import hashlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import s18_dre_helpers as X

R = X.ROOT
W15, DRE_DIR, DR = R / "docs/otchety/harj_struct/W15", R / "docs/otchety/harj_struct/DRE", R / "docs/otchety/harj_struct/W15/DR"
PQ = R / "data/regen/harj_struct/W15/DR"
pytestmark = pytest.mark.skipif(bool(X.MUT) or not (DRE_DIR / "DRE_HIST_T1.csv").exists(), reason="мутанты / нет боевых выходов")
HEAD, DRE, W9, DRR = "# ", X.HT.DRE, X.HT.W9, X.HT.DRR


def q(rv, f):
    r = rv / f
    return r - np.log(r) - 1.0


@pytest.fixture(scope="module")
def d():
    pe, pr, rk = (pd.read_parquet(PQ / "W15-DRe.parquet"), pd.read_parquet(PQ / "W15-DRr.parquet"), pd.read_parquet(R / "data/regen/harj_struct/R/rck.parquet"))
    rv = rk["rv"].to_numpy(float)
    lw, le, lr = q(rv, pe["W9"].to_numpy(float)), q(rv, pe["F"].to_numpy(float)), q(rv, pr["F"].to_numpy(float))
    rd = lambda n: pd.read_csv(DRE_DIR / n, comment="#")                                                      # noqa: E731
    return dict(pe=pe, pr=pr, rk=rk, rv=rv, lw=lw, le=le, lr=lr, t1=rd("DRE_HIST_T1.csv"), t2=rd("DRE_HIST_T2.csv"), t3=rd("DRE_HIST_T3.csv"), tp=pd.DatetimeIndex(rk["t_plus"]))


def test_inputs_rv_equals_rck_bitwise_and_calendar(d):
    assert np.array_equal(d["pe"]["rv"].to_numpy(float), d["rv"]) and np.array_equal(d["pr"]["rv"].to_numpy(float), d["rv"])
    assert len(d["tp"]) == 2198 and str(d["tp"][0].date()) == "2018-01-04" and str(d["tp"][-1].date()) == "2026-11-10" and (d["tp"] == X.DAY).sum() == 1


def test_t1_qlike_and_delta_from_parquet(d):
    t1 = d["t1"].set_index("base")
    assert t1["n"].eq(2198).all() and t1.loc[W9, "qlike_dre"] == pytest.approx(d["le"].mean(), rel=1e-11)
    assert t1.loc[W9, "qlike_base"] == pytest.approx(d["lw"].mean(), rel=1e-11) and t1.loc[DRR, "qlike_base"] == pytest.approx(d["lr"].mean(), rel=1e-11)
    for b, lb in ((W9, d["lw"]), (DRR, d["lr"])):
        assert t1.loc[b, "delta_pct"] == pytest.approx(100 * (d["le"].mean() - lb.mean()) / lb.mean(), rel=1e-10) and t1.loc[b, "delta_abs"] == pytest.approx((d["le"] - lb).mean(), rel=1e-10)
        assert t1.loc[b, "p_dm"] == pytest.approx(X.nw_p(d["le"], lb), rel=1e-8)
    qw, qe = d["lw"].mean(), d["le"].mean()
    for b in ("K2", "K3"):
        assert t1.loc[b, "A_pp"] == pytest.approx(100 * (qw - qe) / t1.loc[b, "qlike_base"], rel=1e-10)
    assert list(t1["p_holm5"]) == pytest.approx(X.holm(list(t1["p_dm"]), 5), rel=1e-9) and (t1["N"] == 1091).all()
    assert list(t1["p_N"]) == pytest.approx([min(1.0, 1091 * p) for p in t1["p_dm"]], rel=1e-9)


def test_t1_against_eval_table_of_w15(d):
    ev = pd.read_csv(DR / "EVAL_TABLE.csv", comment="#")
    r = ev[ev["series"] == DRE].iloc[0]
    t1 = d["t1"].set_index("base")
    assert r["qlike"] == pytest.approx(t1[["qlike_dre"]].iloc[0, 0], abs=6e-7)
    for b, c in ((W9, "W9-U1n"), (DRR, "abl"), ("K1", "K1"), ("K2", "K2"), ("K3", "K3")):
        assert (t1.loc[b, "delta_pct"], t1.loc[b, "lo90_pct"], t1.loc[b, "hi90_pct"]) == pytest.approx((r["d_%s_pct" % c], r["lo90_%s" % c], r["hi90_%s" % c]), abs=2e-6)


def test_against_w15_main_row_and_input_shas(d):
    mn = pd.read_csv(W15 / "W15_MAIN.csv", comment="#")
    row = mn[mn["hypothesis"] == "ctl|W15-DR1|W15-DRe"]
    assert len(row) == 1 and row["qlike_b"].iloc[0] == pytest.approx(d["t1"]["qlike_dre"].iloc[0], rel=1e-12)
    hdr = [x for x in (DRE_DIR / "DRE_HIST_T1.csv").read_text(encoding="utf-8").splitlines() if x.startswith("# входы sha256:")][0]
    sha = dict(kv.split("=", 1) for kv in hdr.split(":", 1)[1].strip().split("; "))
    for rel, want in sha.items():
        p = R / rel
        if p.exists():
            assert hashlib.sha256(p.read_bytes()).hexdigest() == want, rel
    assert any(k.endswith("W15-DRe.parquet") for k in sha) and any(k.endswith("rck.parquet") for k in sha)


def test_t2_all_day_nodrop_top22_from_parquet(d):
    t2, tp, le, lw = d["t2"], d["tp"], d["le"], d["lw"]
    act = int((d["pe"]["F"].to_numpy(float) != d["pe"]["W9"].to_numpy(float)).sum())
    a = t2[(t2["base"] == W9) & (t2["item"] == "all")].iloc[0]
    assert a["n"] == 2198 and a["active_n"] == act and 0 < act < 2198
    day = np.asarray(tp == X.DAY)
    dd = t2[(t2["base"] == W9) & (t2["item"] == "day")].iloc[0]
    assert dd["contrib_abs"] == pytest.approx((le - lw)[day][0] / 2198, rel=1e-10) and dd["contrib_pp"] == pytest.approx(100 * (le - lw)[day][0] / 2198 / lw.mean(), rel=1e-10)
    nd = t2[(t2["base"] == W9) & (t2["item"] == "no_day")].iloc[0]
    assert nd["n"] == 2197 and nd["delta_pct"] == pytest.approx(100 * (le[~day].mean() - lw[~day].mean()) / lw[~day].mean(), rel=1e-10)
    top = np.argsort(le - lw)[:22]
    keep = np.ones(2198, bool)
    keep[top] = False
    tt = t2[(t2["base"] == W9) & (t2["item"] == "no_top22")].iloc[0]
    assert tt["n"] == 2176 and tt["delta_pct"] == pytest.approx(100 * (le[keep].mean() - lw[keep].mean()) / lw[keep].mean(), rel=1e-10) and tt["active_n"] == int((np.asarray(d["pe"]["F"] != d["pe"]["W9"]))[keep].sum())


def test_t2_periods_against_eval_years_and_identity(d):
    ev = pd.read_csv(DR / "EVAL_YEARS.csv", comment="#")
    ev = ev[(ev["series"] == DRE) & (ev["base"] == "-")].set_index("period")
    for b in (W9, DRR):
        y = d["t2"][(d["t2"]["base"] == b) & d["t2"]["item"].isin(("period", "half"))].set_index("key")
        assert set(y.index) == set(ev.index) and (y["n"] == ev.loc[y.index, "n"]).all() and np.allclose(y["qlike_dre"], ev.loc[y.index, "q_series"], atol=1e-12, rtol=1e-11)
        p = y[y["n"] > 0]
        tot = d["t2"][(d["t2"]["base"] == b) & (d["t2"]["item"] == "all")].iloc[0]["delta_pct"]
        per = d["t2"][(d["t2"]["base"] == b) & (d["t2"]["item"] == "period")]
        assert per["contrib_pp"].sum() == pytest.approx(tot, abs=1e-9) and per["n"].sum() == 2198 and len(p) > 0


def test_t3_from_parquet(d):
    t3 = d["t3"]
    dd = d["le"] - d["lw"]
    s2, lag = X.nw_var(dd)
    o = t3.iloc[0]
    assert o["n"] == 2198 and o["lag"] == lag and o["sigma_lr"] == pytest.approx(np.sqrt(s2), rel=1e-9) and o["sd_d"] == pytest.approx(dd.std(ddof=1), rel=1e-10)
    for h in (0.25, 0.5, 0.885, 3.12):
        assert o["n_req_%g" % h] == int(np.ceil((100 * X.Z90 * np.sqrt(s2) / (h * d["lw"].mean())) ** 2))


def test_text_claim_f_equals_w9_before_inclusion_630_dates(d):
    """Отчёт утверждает «до включения (630 дат) F = W9 копией»: первые 630 дат DRe совпадают с W9 (фактически подряд совпадают больше — до первой активной даты)."""
    same = (d["pe"]["F"].to_numpy(float) == d["pe"]["W9"].to_numpy(float))
    assert same[:630].all() and "до включения (630 дат)" in (DRE_DIR / "DRE_HIST.md").read_text(encoding="utf-8")


def test_md_sections_present_and_no_nan():
    md = (DRE_DIR / "DRE_HIST.md").read_text(encoding="utf-8")
    for s in ("## Таблица 1", "## Таблица 2", "## Таблица 3", "## Проверки допуска, фактически выполненные для DRe", "### Выполнено на DRe", "### Только для DR1", "### Для DRe не делалось", "Статус: посчитано по сохранённым рядам"):
        assert s in md
    assert "nan" not in md.lower()


def test_check_cli_rc0_and_snapshot_unchanged():
    watch = [R / "docs/otchety/harj_x1/CHECKPOINT.json", R / "docs/otchety/harj_x1/ALL_TRIALS.csv"] + sorted(DRE_DIR.glob("*")) + sorted(W15.glob("*.csv")) + sorted(DR.glob("*"))
    before = X.snap(watch)
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.dre_hist", "--check"], cwd=R, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and r.stdout.startswith("OK"), r.stdout + r.stderr[-500:]
    assert X.snap(watch) == before
