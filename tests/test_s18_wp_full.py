"""W5-P, независимая проверка `wp_full.py` (Ж-281): пересчёт 24 строк FULL_TABLE и P1S_SCALE своим кодом, P2 против K2/K3 вторым бутстрапом, `--check` только читает, мутанты на копиях таблицы и кода.
Формулы — из `test_s18_wp_eval.py` (свои, не `a_eval_*`); код `wp_full.py` / оценщика не правится."""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import test_s18_wp_eval as T
import test_s18_wp_ver as V

ROOT, DOC, H = T.ROOT, T.DOC, T.H
FULL, SCALE = DOC / "FULL_TABLE.csv", DOC / "P1S_SCALE.csv"
SERIES = ("W5-P1", "W5-P2", "W5-P1s", "W5-P1e")
BASES = ("W4-O1a", "W1-A", "S-RCK", "S-RCD", "K2", "K3")


@functools.lru_cache(None)
def inputs():
    y, tp, F = T.data()
    F = dict(F)
    F["W4-O1a"] = pd.read_parquet(H / "W4/O/W4-O1a.parquet")["F"].to_numpy(float)
    return y, tp, F


def full_df():
    return pd.read_csv(FULL, comment="#", keep_default_na=False)


def boot10k(lh, lb, seed=7, B=10000):
    """Второй независимый бутстрап: другой seed, B = 10 000 (порциями)."""
    n = len(lh)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B // 1000):
        idx = np.empty((1000, n), np.int32)
        idx[:, 0] = rng.integers(0, n, 1000)
        new, st = rng.random((1000, n)) < T.BOOT_P, rng.integers(0, n, (1000, n))
        for t in range(1, n):
            idx[:, t] = np.where(new[:, t], st[:, t], (idx[:, t - 1] + 1) % n)
        out.append(100 * (lh[idx].mean(1) - lb[idx].mean(1)) / lb.mean())
    return np.concatenate(out)


def check_full(df, N=1022, boot=True) -> list:
    y, tp, F = inputs()
    st = pd.read_csv(T.DOC / "EVAL_STATS.csv", comment="#")
    fam = st[(st["kind"] == "main") & (st["window"] == "M")]
    bad, ix = [], T.boot_idx(len(y))
    for _, r in df.iterrows():
        lh, lb = T.ql(y, F[r["series"]]), T.ql(y, F[r["base"]])
        tag = "%s|%s" % (r["series"], r["base"])
        d = lh - lb
        t = -d.mean() / np.sqrt(T.nw_var(d))
        p = 1 - norm.cdf(t)
        if abs(lh.mean() - r["qlike_h"]) > 1e-9 or abs(lb.mean() - r["qlike_b"]) > 1e-9:
            bad.append(tag + ": QLIKE")
        if abs(100 * d.mean() / lb.mean() - r["delta_pct"]) > 1e-7:
            bad.append(tag + ": Δ %")
        if abs(p - r["p_dm"]) > 1e-6:
            bad.append(tag + ": p DM")
        if boot:
            bd = 100 * (lh[ix].mean(1) - lb[ix].mean(1)) / lb.mean()
            lo, hi = np.percentile(bd, [5, 95])
            tol = 0.04 * (r["hi90"] - r["lo90"])
            if abs(lo - r["lo90"]) > tol or abs(hi - r["hi90"]) > tol or abs((bd >= 0).mean() - r["p_boot"]) > 0.02:
                bad.append(tag + ": бутстрап")
        f = fam[(fam["series"] == r["series"]) & (fam["base"] == r["base"])]
        if r["family_hyp"] != "":
            if f.empty or f.iloc[0]["hypothesis"] != r["family_hyp"] or abs(f.iloc[0]["p_holm_N"] - r["p_adj"]) > 1e-9 or abs(f.iloc[0]["delta_pct"] - r["delta_pct"]) > 1e-9:
                bad.append(tag + ": строка семейства не из EVAL_STATS")
            if not r["adj"].startswith("Холм N %d" % N):
                bad.append(tag + ": подпись семейства не «Холм N %d»" % N)
        else:
            if not f.empty:
                bad.append(tag + ": строка семейства не помечена")
            if abs(min(1.0, N * p) - r["p_adj"]) > 1e-9 or str(N) not in r["adj"]:
                bad.append(tag + ": Бонферрони N = %d" % N)
    return bad


# ───────── (1) 24 строки ─────────
def test_full_table_24_rows_recomputed_from_parquet():
    df = full_df()
    assert len(df) == 24 and list(zip(df["series"], df["base"])) == [(s, b) for s in SERIES for b in BASES] and T.key_n() == 1022
    assert check_full(df, T.key_n()) == []
    assert (df["family_hyp"] != "").sum() == 4


def test_p2_vs_k2_k3_second_bootstrap_and_robustness():
    y, tp, F = inputs()
    df = full_df().set_index(["series", "base"])
    for b, hi_claim in (("K2", -0.239), ("K3", -0.511)):
        lh, lb = T.ql(y, F["W5-P2"]), T.ql(y, F[b])
        r = df.loc[("W5-P2", b)]
        bd = boot10k(lh, lb)
        lo, hi = np.percentile(bd, [5, 95])
        d = lh - lb
        keep = np.arange(len(y)) != int(np.where(tp == pd.Timestamp("2022-02-24"))[0][0])
        p5 = 1 - norm.cdf(-d.mean() / np.sqrt(T.nw_var(d, 5)))
        wo = 100 * d[keep].mean() / lb[keep].mean()
        pwo = 1 - norm.cdf(-d[keep].mean() / np.sqrt(T.nw_var(d[keep])))
        o = np.sort(d)
        print("P2|%s: Δ %.3f, CI [%.2f; %.2f] (оценщик [%.2f; %.2f]), p_boot %.4f (%.4f), p DM лаг 8 %.4f, лаг 5 %.4f; без 24.02.2022: Δ %.3f p %.3f; без 22 лучших: %.3f %%"
              % (b, r["delta_pct"], lo, hi, r["lo90"], r["hi90"], (bd >= 0).mean(), r["p_boot"], r["p_dm"], p5, wo, pwo, 100 * o[22:].mean() * len(o) / (len(o) - 22) / lb.mean()))
        tol = 0.03 * (r["hi90"] - r["lo90"])
        assert abs(lo - r["lo90"]) < tol and abs(hi - r["hi90"]) < tol and abs((bd >= 0).mean() - r["p_boot"]) < 0.01 and hi < 0
        assert 0.04 < r["p_dm"] < 0.07 and r["p_adj"] == 1.0, "исходное p 0,049–0,066; Бонферрони 1022 → 1"
        assert wo < 0 < -wo * 100 and abs(hi_claim - r["hi90"]) < 1e-3


def test_p2_months_params_k_nclip_pool_match_parquet():
    """Ж-281 п. 1: по каждому из 75 месяцев свой пул, T, параметры (b, σ), k_T и число обрезанных строк = parquet."""
    D = V.base()
    p2 = pd.read_parquet(H / "W5/P/W5-P2.parquet")
    ref = p2.groupby("refit").first()
    ref = ref[ref["active"].to_numpy(bool)]
    assert len(ref) == 75
    worst = np.zeros(3)
    for t, r in ref.iterrows():
        a = int(np.where(D["d"] == np.datetime64(t))[0][0])
        P = np.where(D["tp"] <= D["d"][a])[0]
        Tn = P[~D["masks"]["main"][P]]
        assert len(P) == r["n_pool"] and len(Tn) == r["n_train"] and D["tp"][P].max() <= D["d"][a], "пул / T / закрытость пар"
        Z = D["Z"]["main"]
        mu, sd = Z[Tn].mean(0), Z[Tn].std(0, ddof=1)
        f = lambda A: np.clip((A - mu) / sd, -4, 4)  # noqa: E731
        mk = lambda X: np.hstack([np.ones((len(X), 1)), f(X), f(X) ** 2])  # noqa: E731
        nxt = a + int((p2["refit"] == t).sum())
        R = np.arange(a, nxt)
        R = R[~D["masks"]["main"][R]]
        QT, QR = mk(Z[Tn]), mk(Z[R])
        U = D["rv"][Tn] / D["F0"][Tn]
        b, s = V.ref_dist(QT, np.log(U), V.LAM)
        hT, hR = QT @ b + 0.5 * np.exp(2 * s), QR @ b + 0.5 * np.exp(2 * s)
        k = np.log(np.mean(U * np.exp(-hT)))
        worst = np.maximum(worst, [np.abs(b - r[["p%d" % i for i in range(7)]].to_numpy(float)).max(), abs(s - r["p7"]), abs(k - r["k"])])
        assert int(np.sum((hR < hT.min()) | (hR > hT.max()))) == int(r["nclip"]), "число обрезанных строк"
    print("P2 по 75 месяцам: max |b − parquet| %.2e, |σ̂ − parquet| %.2e, |k_T − parquet| %.2e" % tuple(worst))
    assert worst.max() < 1e-4


# ───────── (3) P1S_SCALE ─────────
def test_p1s_scale_csv_recomputed():
    y, tp, F = inputs()
    sc = pd.read_csv(SCALE, comment="#").set_index("key")
    p1, p1s = pd.read_parquet(H / "W5/P/W5-P1.parquet"), pd.read_parquet(H / "W5/P/W5-P1s.parquet")
    act = (p1["active"] & ~p1["masked"]).to_numpy()
    dl = np.abs(np.log(F["W5-P1s"] / F["W5-P1"]))[act]
    v = lambda k: float(sc.loc[k, "value"])  # noqa: E731
    assert act.sum() == 1548 and abs(dl.max() - v("max_abs_dlnF")) < 1e-12 and abs(np.median(dl) - v("median_abs_dlnF")) < 1e-12 and int((dl > 1e-6).sum()) == int(v("n_dates_abs_dlnF_gt_1e-6"))
    assert abs(np.corrcoef(np.log(F["W5-P1s"][act]), np.log(F["W5-P1"][act]))[0, 1] - v("corr_lnF")) < 1e-12
    lh, lb = T.ql(y, F["W5-P1s"]), T.ql(y, F["W5-P1"])
    d = lh - lb
    assert abs(lh.mean() - v("qlike_h")) < 1e-9 and abs(100 * d.mean() / lb.mean() - v("delta_pct")) < 1e-7 and abs(1 - norm.cdf(-d.mean() / np.sqrt(T.nw_var(d))) - v("p_dm")) < 1e-6
    D = V.base()
    for sd in (10, 11, 12, 13, 14):
        Ds = KS_null(D, sd)
        for vname, tag in (("wp1", "W5-P1"), ("wp1s", "W5-P1s")):
            df = V.run(Ds, vname)
            a = (df["active"] & ~df["masked"]).to_numpy()
            cost = 100 * (V.KS.qlike(Ds["rv"][a], df["F"].to_numpy()[a]) / V.KS.qlike(Ds["rv"][a], Ds["F0"][a]) - 1)
            assert abs(cost - v("cost_%s_seed%d" % (tag, sd))) < 1e-9
    sds, g1, g1s = [], [], []
    ref, refs = p1.groupby("refit").first(), p1s.groupby("refit").first()
    for t in ref.index[ref["active"].to_numpy(bool)]:
        a = int(np.where(D["d"] == np.datetime64(t))[0][0])
        T_ = np.where(D["tp"] <= D["d"][a])[0]
        T_ = T_[~D["masks"]["main"][T_]]
        Z = D["Z"]["main"][T_]
        z = np.clip((Z - Z.mean(0)) / Z.std(0, ddof=1), -4, 4)
        sd = (z ** 2).std(0, ddof=1)
        sds.append(sd)
        g1.append(ref.loc[t, ["p4", "p5", "p6"]].to_numpy(float))
        g1s.append(refs.loc[t, ["p4", "p5", "p6"]].to_numpy(float) / sd)
    sds, g1, g1s = map(np.array, (sds, g1, g1s))
    for j, zn in enumerate(("z1", "z2", "z3")):
        assert abs(np.median(sds[:, j]) - v("median_sd_T_zq_" + zn)) < 1e-9 and abs(np.median(g1[:, j]) - v("median_gamma_q_P1_" + zn)) < 1e-9
        assert abs(np.max(np.abs(g1s[:, j] - g1[:, j])) - v("max_abs_diff_gamma_q_" + zn)) < 1e-9


def KS_null(D, sd):
    return V.KS.with_rv(D, V.KS.null(D, sd))


# ───────── (4) wp_full: --check только читает, мутанты ─────────
def _snap() -> dict:
    fs = sorted(p for d in (DOC, H / "W5/P") for p in d.rglob("*") if p.is_file()) + [T.CKPT, V.REG.TRIALS]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in fs}


def test_wp_full_check_reads_only_and_agrees():
    before = _snap()
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.wp_full", "--check"], cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)), capture_output=True, text=True)
    assert r.returncode == 0 and "check: ok" in r.stdout, r.stdout + r.stderr
    assert _snap() == before, "--check изменил файлы"
    r2 = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.wp_full", "--write"], cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)), capture_output=True, text=True)
    assert r2.returncode != 0 and "повторная запись" in (r2.stdout + r2.stderr) and _snap() == before, "повторная запись не отказана"


def _mut_df(how):
    df = full_df()
    if how == "sign":
        df["delta_pct"] = -df["delta_pct"]
    elif how == "base_ak":      # база A/K 50/50 подменена W1-A
        m = df["base"] == "W4-O1a"
        df.loc[m, "qlike_b"] = 0.213956907245
        df.loc[m, "delta_pct"] = 100 * (df.loc[m, "qlike_h"] - 0.213956907245) / 0.213956907245
    elif how == "n1":
        df["p_adj"] = np.where(df["family_hyp"] == "", df["p_dm"], df["p_adj"])
        df["adj"] = df["adj"].str.replace("1022", "1")
    elif how == "n24_text":      # на этих данных N = 24 и N = 1022 дают одинаковое p_adj = 1 (min p DM вне семейства 0,0487): ловится только подписью
        df["adj"] = df["adj"].str.replace("1022", "24")
    elif how == "family_bonf":
        m = df["family_hyp"] != ""
        df.loc[m, "adj"] = "Бонферрони min(1, 1022·p) — верхняя граница, справочно"
    elif how == "family_extra":
        m = (df["series"] == "W5-P2") & (df["base"] == "S-RCK")
        df.loc[m, "family_hyp"] = "H-P2"
    return df


@pytest.mark.parametrize("how", ["sign", "base_ak", "n1", "n24_text", "family_bonf", "family_extra"],
                         ids=["MPf1_znak_Delta", "MPf2_baza_A_K_podmenena", "MPf3_N_ravno_1", "MPf3b_N_24_v_podpisi", "MPf4_semejstvo_pod_Bonferroni", "MPf5_stroka_semejstva_lishnyaya"])
def test_table_mutants_caught(how):
    assert check_full(_mut_df(how), boot=False) != []


@functools.lru_cache(None)
def _honest_inputs():
    from models_v2.s18 import wp_full as WF
    return WF, WF.load()


def _mutant_module(tmp_path, a, b, name):
    src = (ROOT / "models_v2/s18/wp_full.py").read_text()
    assert a in src, a
    f = tmp_path / (name + ".py")
    f.write_text(src.replace(a, b, 1))
    spec = importlib.util.spec_from_file_location(name, f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("a,b", [('delta_pct=r["delta_pct"]', 'delta_pct=-r["delta_pct"]'),
                                 ("b, ls, tp, allm)", '("S-RCK" if b == "W4-O1a" else b), ls, tp, allm)'),
                                 ('min(1.0, N * float(r["p_dm"]))', 'min(1.0, 1 * float(r["p_dm"]))'),
                                 ('padj, adj, hyp = float(f["p_holm_N"]), ', 'padj, adj, hyp = float(f["p_dm"]), ')],
                         ids=["MPf6_kod_znak", "MPf7_kod_baza_A_K", "MPf8_kod_N1", "MPf9_kod_semejstvo_syroe_p"])
def test_code_mutants_caught(tmp_path, a, b):
    WF, (rv, tp, F, ls) = _honest_inputs()
    assert check_full(WF.full(rv, tp, F, ls, 1022), boot=False) == []
    m = _mutant_module(tmp_path, a, b, "wp_full_mut")
    try:
        df = m.full(rv, tp, F, ls, 1022)
    except SystemExit:
        return                                         # сам код отказал (сверка со строкой семейства)
    assert check_full(df, boot=False) != []
