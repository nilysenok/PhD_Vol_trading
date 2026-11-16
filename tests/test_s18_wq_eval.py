"""W6-Q, стадия 4 проверки: независимый пересчёт FULL_TABLE (18 строк), переобучение Q1/Q2 в 7 месяцах, PIT боевого пути на реальных рядах, DECOMP / DAY_0224 / SENS, `wq_full --check` только читает, мутанты MQ18–MQ22.
Формулы свои (`test_s18_wp_eval`: QLIKE, DM NW-8, стационарный бутстрап), не `a_eval_*`; код `wq_*` не правится. Реальная RV читается только в рядах, уже посчитанных после допуска."""
from __future__ import annotations

import ast
import functools
import hashlib
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import test_s18_wp_eval as T
import test_s18_wq_ver as V
from test_s18_wq_ver import QW, ROOT, QD

H = T.H
OUTS = ("FULL_TABLE", "DECOMP", "DAY_0224", "SENS")
SER, BASES = ("W6-Q1", "W6-Q2"), ("W5-P1", "W5-P1s", "W5-P2", "W4-O1a", "W1-A", "S-RCK", "S-RCD", "K2", "K3")
MARK = "не независимое подтверждение"


@functools.lru_cache(None)
def inputs():
    y, tp, F = T.data()
    F = dict(F)
    for k, p in (("W4-O1a", "W4/O/W4-O1a.parquet"), ("W3-K1d", "W3/K/W3-K1d.parquet"), ("W3-K1a", "W3/K/W3-K1a.parquet")) + tuple((s, "W6/Q/%s.parquet" % s) for s in ("W6-Q1", "W6-Q2", "W6-Q1L", "W6-Q1e")):
        F[k] = pd.read_parquet(H / p)["F"].to_numpy(float)
    return y, tp, F


def n_key():
    return json.loads(T.CKPT.read_text())["S.W6.Q.registered"]["n"]


def csv(name):
    return pd.read_csv(QD / (name + ".csv"), comment="#", keep_default_na=False)


def check_full(df, N, boot=True) -> list:
    y, tp, F = inputs()
    fam = pd.read_csv(QD / "EVAL_STATS.csv", comment="#")
    fam = fam[(fam["kind"] == "main") & (fam["window"] == "M")]
    bad, ix = [], (T.boot_idx(len(y)) if boot else None)
    for _, r in df.iterrows():
        lh, lb, tag = T.ql(y, F[r["series"]]), T.ql(y, F[r["base"]]), "%s|%s" % (r["series"], r["base"])
        d = lh - lb
        p = 1 - norm.cdf(-d.mean() / np.sqrt(T.nw_var(d)))
        for ok, what in ((abs(lh.mean() - r["qlike_h"]) < 1e-9 and abs(lb.mean() - r["qlike_b"]) < 1e-9, "QLIKE"), (abs(100 * d.mean() / lb.mean() - r["delta_pct"]) < 1e-7, "Δ %"), (abs(p - r["p_dm"]) < 1e-6, "p DM")):
            bad += [] if ok else ["%s: %s" % (tag, what)]
        if boot:
            bd = 100 * (lh[ix].mean(1) - lb[ix].mean(1)) / lb.mean()
            lo, hi = np.percentile(bd, [5, 95])
            tol = 0.04 * (r["hi90"] - r["lo90"])
            bad += [] if abs(lo - r["lo90"]) <= tol and abs(hi - r["hi90"]) <= tol and abs((bd >= 0).mean() - r["p_boot"]) <= 0.02 else [tag + ": бутстрап"]
        f = fam[(fam["series"] == r["series"]) & (fam["base"] == r["base"])]
        if r["family_hyp"] != "":
            ok = not f.empty and f.iloc[0]["hypothesis"] == r["family_hyp"] and abs(f.iloc[0]["p_holm_N"] - r["p_adj"]) < 1e-9 and r["adj"].startswith("Холм N %d" % N) and int(f.iloc[0]["n_holm"]) == N
        else:
            ok = f.empty and abs(min(1.0, N * p) - r["p_adj"]) < 1e-9 and str(N) in r["adj"]
        bad += [] if ok else [tag + ": p после поправки / подпись N %d" % N]
    return bad


def test_full_table_18_rows_recomputed():
    df = csv("FULL_TABLE")
    assert len(df) == 18 and list(zip(df["series"], df["base"])) == [(s, b) for s in SER for b in BASES] and n_key() == 1026
    assert check_full(df, n_key()) == []
    assert 0 < (df["family_hyp"] != "").sum() < 18
    q1 = df[df["series"] == "W6-Q1"].set_index("base")
    assert abs(q1.loc["S-RCK", "qlike_h"] - 0.211947) < 1e-6 and abs(q1.loc["S-RCK", "delta_pct"] + 1.432) < 1e-3 and abs(q1.loc["W5-P1", "delta_pct"] + 0.299) < 1e-3 and abs(q1.loc["W5-P2", "delta_pct"] - 0.632) < 1e-3
    print("полная таблица: 18 строк пересчитаны; Q1 к S-RCK %.3f %%, к P1 %.3f %%, к P2 %+.3f %%" % tuple(q1.loc[b, "delta_pct"] for b in ("S-RCK", "W5-P1", "W5-P2")))


def test_second_bootstrap_key_rows():
    """Второй бутстрап (B = 10 000, seed 7) для строк с p_DM < 0,1 к бустингам: интервал и p."""
    y, tp, F = inputs()
    import test_s18_wp_full as PF
    df = csv("FULL_TABLE").set_index(["series", "base"])
    for s, b in (("W6-Q1", "K3"), ("W6-Q2", "K2"), ("W6-Q2", "K3"), ("W6-Q1", "W5-P1")):
        lh, lb = T.ql(y, F[s]), T.ql(y, F[b])
        bd = PF.boot10k(lh, lb)
        lo, hi = np.percentile(bd, [5, 95])
        r = df.loc[(s, b)]
        print("%s|%s: Δ %.3f, [%.2f; %.2f] (оценщик [%.2f; %.2f]), p_boot %.4f (%.4f), p_adj %.3f" % (s, b, r["delta_pct"], lo, hi, r["lo90"], r["hi90"], (bd >= 0).mean(), r["p_boot"], r["p_adj"]))
        assert abs(lo - r["lo90"]) < 0.04 * (r["hi90"] - r["lo90"]) and abs(hi - r["hi90"]) < 0.04 * (r["hi90"] - r["lo90"]) and abs((bd >= 0).mean() - r["p_boot"]) < 0.02


def _real():
    d = V.D()
    return d, d["rv"] / d["F0"]


def test_independent_refit_q1_q2_seven_months():
    """Свой код (V.own_newton / замкнутая форма ln U, z̃ по T, z̃²/sd_T, k_T) в 7 месяцах = параметры и k_T в parquet; пул t⁺ ≤ D."""
    d, U = _real()
    mo, lam = V.months(d), np.r_[0, [0.25] * 3, [0.5] * 3]
    worst = {"Q1": np.zeros(2), "Q2": np.zeros(2)}
    for var, nm in (("W6-Q1", "Q1"), ("W6-Q2", "Q2")):
        pq = pd.read_parquet(H / ("W6/Q/%s.parquet" % var))
        g = pq.groupby("refit").first()
        for i in (0, 10, 20, 35, 50, 60, 73):
            m = mo[i]
            r = g.loc[pq["refit"].iloc[int(m["R"][0])]]
            X, _ = V.own_X(m, True)
            assert len(m["T"]) == int(r["n_train"]) and d["tp"][m["T"]].max() <= pq["refit"].iloc[int(m["R"][0])], "T / закрытость пар"
            th = V.own_newton(X, U[m["T"]], lam) if nm == "Q1" else np.linalg.solve(X.T @ X / len(X) + np.diag(2 * lam), X.T @ np.log(U[m["T"]]) / len(X))
            k = np.log(np.mean(U[m["T"]] * np.exp(-X @ th)))
            worst[nm] = np.maximum(worst[nm], [np.abs(th - r[["p%d" % j for j in range(7)]].to_numpy(float)).max(), abs(k - r["k"])])
    print("переобучение: max |θ − parquet|, |k_T − parquet|: Q1 %.2e %.2e; Q2 %.2e %.2e" % (*worst["Q1"], *worst["Q2"]))
    assert max(w.max() for w in worst.values()) < 1e-8


def test_real_series_reproduced_and_pit_on_battle_path():
    """Боевой `wq_walk.walk` на реальном мире воспроизводит F всех 4 рядов побитно; порча будущего (RV t⁺ > d*, F⁰, z d > d*) не меняет F ≤ d* побитно."""
    d, rng = V.D(), np.random.default_rng(64)
    for var, vid in (("wq1", "W6-Q1"), ("wq2", "W6-Q2"), ("wq1l", "W6-Q1L"), ("wq1e", "W6-Q1e")):
        pq = pd.read_parquet(H / ("W6/Q/%s.parquet" % vid))["F"].to_numpy(float)
        assert QW.assemble(d, var, QW.walk(d, var))["F"].to_numpy(float).tobytes() == pq.tobytes(), vid
        for i in (900, 1400, 2000):
            ds, C = d["d"][i], dict(d, rv=d["rv"].copy(), F0=d["F0"].copy(), Z={k: z.copy() for k, z in d["Z"].items()})
            ft, fd = d["tp"] > ds, d["d"] > ds
            C["rv"][ft] *= np.exp(rng.normal(0, 1.5, ft.sum()))
            C["F0"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
            for z in C["Z"].values():
                z[fd] += rng.normal(0, 2.0, z[fd].shape)
            assert QW.assemble(C, var, QW.walk(C, var))["F"].to_numpy(float)[: i + 1].tobytes() == pq[: i + 1].tobytes(), "%s: порча после d* меняет прогноз" % vid


def test_decomp_day_sens_recomputed():
    y, tp, F = inputs()
    ls = {k: T.ql(y, v) for k, v in F.items()}
    q0 = ls["S-RCK"].mean()
    dl = lambda k: 100 * (ls[k].mean() - q0) / q0  # noqa: E731
    dc = csv("DECOMP").set_index(["series", "part"])
    q1 = dc.loc["W6-Q1"]
    parts = (dl("W3-K1d"), dl("W6-Q1L") - dl("W3-K1d"), dl("W6-Q1") - dl("W6-Q1L"))
    assert np.allclose(q1["delta_pct_vs_S_RCK"].to_numpy(), parts, atol=1e-9) and abs(sum(parts) - dl("W6-Q1")) < 1e-12
    print("разложение Q1: уровень %+.3f, линейная %+.3f, квадраты %+.3f, итого %+.3f" % (*parts, dl("W6-Q1")))
    assert np.allclose(dc.loc["W6-Q2"]["delta_pct_vs_S_RCK"].to_numpy(), (dl("W3-K1d"), dl("W6-Q2") - dl("W3-K1d")), atol=1e-9)
    i = int(np.where(tp == pd.Timestamp("2022-02-24"))[0][0])
    dy = csv("DAY_0224").set_index(["series", "base"])
    for (s, b), r in dy.iterrows():
        dd = ls[s] - ls[b]
        keep = np.arange(len(y)) != i
        assert r["n_wo"] == 2197 and abs(r["day_contrib_pp"] - 100 * dd[i] / len(y) / ls[b].mean()) < 1e-9 and abs(r["delta_wo_pct"] - 100 * dd[keep].mean() / ls[b][keep].mean()) < 1e-7
        assert abs(r["delta_full_pct"] - 100 * dd.mean() / ls[b].mean()) < 1e-9
    r = dy.loc[("W6-Q1", "S-RCK")]
    print("день 24.02.2022: Q1 к S-RCK полный %.3f %%, без дня %.3f %%; к P1 без дня %.3f %% (p DM %.4f)" % (r["delta_full_pct"], r["delta_wo_pct"], dy.loc[("W6-Q1", "W5-P1"), "delta_wo_pct"], dy.loc[("W6-Q1", "W5-P1"), "p_dm_wo"]))
    for _, r in csv("SENS").iterrows():
        dd = ls[r["series"]] - ls[r["base"]]
        top = np.argsort(dd)[:22]
        keep = np.ones(len(dd), bool)
        keep[top] = False
        assert abs(r["top22_contrib_pp"] - 100 * dd[top].sum() / len(dd) / ls[r["base"]].mean()) < 1e-9
        assert abs(r["delta_wo_top22_pct"] - 100 * (ls[r["series"]][keep].mean() - ls[r["base"]][keep].mean()) / ls[r["base"]][keep].mean()) < 1e-7


def test_day_0224_not_removed_nor_tuned():
    """Основная оценка — на 2198 датах (день не удалён, не в маске), в коде рядов и штрафов дата не фигурирует."""
    y, tp, F = inputs()
    i = int(np.where(tp == pd.Timestamp("2022-02-24"))[0][0])
    for vid in ("W6-Q1", "W6-Q2", "W6-Q1L", "W6-Q1e"):
        pq = pd.read_parquet(H / ("W6/Q/%s.parquet" % vid))
        assert len(pq) == 2198 and not bool(pq["masked"].iloc[i]) and bool(pq["active"].iloc[i]) and pq["t_plus"].iloc[i] == pd.Timestamp("2022-02-24")
        assert pq["masked"].sum() in (1, 22)
    assert len(csv("FULL_TABLE")) == 18
    for f in ("wq_model.py", "wq_walk.py", "wq_chk.py"):
        assert "2022-02-24" not in (ROOT / "models_v2/s18" / f).read_text(encoding="utf-8") and "20220224" not in (ROOT / "models_v2/s18" / f).read_text(encoding="utf-8"), f
    assert "2022-02-24" in (ROOT / "models_v2/s18/wq_full.py").read_text(encoding="utf-8"), "день — только в отдельной диагностике wq_full"


def tree_hash():
    fs = [p for d in (QD, H / "W6/Q") for p in sorted(d.rglob("*")) if p.is_file()] + [T.CKPT, T.CKPT.with_name("ALL_TRIALS.csv")]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in fs if p.exists()}


def test_wq_full_check_reads_only_and_matches():
    h0 = tree_hash()
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.wq_full", "--check"], cwd=ROOT, capture_output=True, text=True)
    print(r.stdout.strip().splitlines()[-1])
    assert r.returncode == 0 and "check: ok" in r.stdout and tree_hash() == h0
    r2 = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.wq_full", "--write"], cwd=ROOT, capture_output=True, text=True)
    assert r2.returncode != 0 and tree_hash() == h0, "повторная запись отказана"


def a_readonly(fn, root):
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    fn(root)
    after = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert before == after, "проверка изменила файлы"


def a_header_and_literals(src, heads):
    assert all(MARK in h for h in heads), "нет пометки о просмотре"
    nums = {n.value for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Constant) and isinstance(n.value, float)}
    assert nums <= {0.0, 1.0, 100.0, 1e-9}, "число вписано в генератор: %s" % (nums - {0.0, 1.0, 100.0, 1e-9})


def test_honest_header_literals_readonly(tmp_path):
    heads = [(QD / (n + ".csv")).read_text(encoding="utf-8").splitlines()[0] for n in OUTS]
    a_header_and_literals((ROOT / "models_v2/s18/wq_full.py").read_text(encoding="utf-8"), heads)
    (tmp_path / "a.csv").write_text("x", encoding="utf-8")
    a_readonly(lambda r: sorted(p.read_text() for p in r.iterdir()), tmp_path)
    y, tp, F = inputs()
    yr = pd.Series(T.ql(y, F["W6-Q1"])).groupby(tp.year).mean().mean()
    assert abs(yr - T.ql(y, F["W6-Q1"]).mean()) > 1e-5, "среднее годовых отличается от QLIKE на всех датах (MQ17/20)"


def _full_mut(how):
    df = csv("FULL_TABLE").copy()
    df["p_adj"] = df["p_adj"].astype(float)
    nf = df["family_hyp"] == ""
    if how == "znak":
        df["delta_pct"] = -df["delta_pct"]
    elif how == "baza_podmenena":
        df["qlike_b"] = df["qlike_b"].iloc[::-1].to_numpy()
    elif how == "N_ravno_2":                      # N = 18 или 1026 на данных неотличимы (все p_DM вне семейства > 0,2 → 1); различает малое N
        df.loc[nf, "p_adj"] = np.minimum(1, 2 * df.loc[nf, "p_dm"])
    elif how == "N_ravno_edinitse":
        df.loc[nf, "p_adj"] = df.loc[nf, "p_dm"]
    elif how == "podpis_N_1025":
        df["adj"] = df["adj"].str.replace("1026", "1025")
    elif how == "semejstvo_ne_pomecheno":
        df["family_hyp"] = ""
    elif how == "p_semejstva_syroe":
        df.loc[~nf, "p_adj"] = df.loc[~nf, "p_dm"]
    elif how == "qlike_srednee_godovyh":
        y, tp, F = inputs()
        df["qlike_h"] = [pd.Series(T.ql(y, F[s])).groupby(tp.year).mean().mean() for s in df["series"]]
    elif how == "chislo_podmeneno":
        df.loc[0, "qlike_h"] = 0.2119
    return df


@pytest.mark.parametrize("how", ["znak", "baza_podmenena", "N_ravno_2", "N_ravno_edinitse", "podpis_N_1025", "semejstvo_ne_pomecheno", "p_semejstva_syroe", "qlike_srednee_godovyh", "chislo_podmeneno"])
def test_mq18_mq21_full_table_mutants_caught(how):
    assert check_full(_full_mut(how), 1026, boot=False), how


def test_mq19_mq21_mq22_mutants(tmp_path):
    src = (ROOT / "models_v2/s18/wq_full.py").read_text(encoding="utf-8")
    heads = [(QD / (n + ".csv")).read_text(encoding="utf-8").splitlines()[0] for n in OUTS]
    for bad_args in ((src, [h.replace(MARK, "") for h in heads]), (src + "\nX = 0.211947\n", heads)):
        with pytest.raises(AssertionError):
            a_header_and_literals(*bad_args)
    (tmp_path / "a.csv").write_text("x", encoding="utf-8")
    with pytest.raises(AssertionError):
        a_readonly(lambda r: (r / "a.csv").write_text("y", encoding="utf-8"), tmp_path)
    with pytest.raises(AssertionError):
        a_readonly(lambda r: (r / "b.csv").write_text("y", encoding="utf-8"), tmp_path)
