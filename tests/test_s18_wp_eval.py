"""W5-P, независимая проверка оценки (стадия 3, 16.11.2026): пересчёт QLIKE, Δ, DM NW-8, бутстрапа и Холма из parquet своим кодом; независимое переобучение P2; PIT P2 на боевом пути; мутации MP12, MP16–MP18 на копиях таблицы.
Формулы записаны заново (не через `w1_eval*`); обучающие данные D_M уже зарегистрированы (S.W5.P.registered), реальная RV читается только как цель ряда."""
from __future__ import annotations

import functools
import json
import re

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import test_s18_wp_ver as V

ROOT, DOC = V.ROOT, V.DOC
H = ROOT / "data/regen/harj_struct"
CKPT = ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"
BOOT_B, BOOT_P = 6000, 1 / 20


def ql(y, f):
    return y / f - np.log(y / f) - 1.0


@functools.lru_cache(None)
def data():
    from models_v2.s16 import x1_w8_diag_core as XK
    rk = pd.read_parquet(H / "R/rck.parquet")
    x, y = XK.load(), rk["rv"].to_numpy(float)
    assert np.array_equal(x["rv"].to_numpy(float), y)
    rd = lambda p: pd.read_parquet(H / p)["F"].to_numpy(float)  # noqa: E731
    F = {"S-RCK": rk["F"].to_numpy(float), "S-RCD": rd("RD/rcd.parquet"), "W1-A": rd("W1/A/W1-A1.parquet"), "K1": x["K1"].to_numpy(float), "K2": x["K2"].to_numpy(float),
         "K3": x["K3"].to_numpy(float), "X1": x["F"].to_numpy(float), "W5-G": x["W5G"].to_numpy(float)}
    for k in ("K1", "K1a", "K1d"):
        F["W3-" + k] = rd("W3/K/W3-%s.parquet" % k)
    for k in ("P1", "P2", "P1s", "P1e"):
        F["W5-" + k] = rd("W5/P/W5-%s.parquet" % k)
    return y, pd.DatetimeIndex(rk["t_plus"]), F


def stats():
    return pd.read_csv(DOC / "EVAL_STATS.csv", comment="#")


def nw_var(d, L=8):
    d = d - d.mean()
    n = len(d)
    return (np.sum(d * d) / n + 2 * sum((1 - l / (L + 1)) * np.sum(d[l:] * d[:-l]) / n for l in range(1, L + 1))) / n


@functools.lru_cache(None)
def boot_idx(n):
    rng = np.random.default_rng(123)
    idx = np.empty((BOOT_B, n), np.int32)
    idx[:, 0] = rng.integers(0, n, BOOT_B)
    new, st = rng.random((BOOT_B, n)) < BOOT_P, rng.integers(0, n, (BOOT_B, n))
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], st[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def holm(ps, N):
    o = np.argsort(ps)
    out, run = np.empty(len(ps)), 0.0
    for j, i in enumerate(o):
        run = max(run, min(1.0, (N - j) * ps[i]))
        out[i] = run
    return out


def check_stats(st, y, tp, F, n_key=1022, boot=True) -> list:
    bad = []
    dmp = {}
    for i, r in st.iterrows():
        m = (tp >= pd.Timestamp(r["first"])) & (tp <= pd.Timestamp(r["last"]))
        lh, lb = ql(y[m], F[r["series"]][m]), ql(y[m], F[r["base"]][m])
        tag = "%s|%s|%s" % (r["hypothesis"], r["series"], r["window"])
        if m.sum() != r["n"] or abs(lh.mean() - r["qlike_h"]) > 1e-9 or abs(lb.mean() - r["qlike_b"]) > 1e-9:
            bad.append("%s: QLIKE / n" % tag)
        if abs(100 * (lh.mean() - lb.mean()) / lb.mean() - r["delta_pct"]) > 1e-7:
            bad.append("%s: Δ %% (знак / база)" % tag)
        if r["window"] != "M":
            continue
        d = lh - lb
        t = -d.mean() / np.sqrt(nw_var(d))
        dmp[i] = 1 - norm.cdf(t)
        if abs(t - r["dm_stat"]) > 1e-6 or abs(dmp[i] - r["p_dm"]) > 1e-6:
            bad.append("%s: DM NW-8" % tag)
        if boot:
            ix = boot_idx(len(y))
            bd = 100 * (lh[ix].mean(1) - lb[ix].mean(1)) / lb.mean()
            lo, hi = np.percentile(bd, [5, 95])
            tol = 0.04 * (r["hi90"] - r["lo90"])      # другой seed и B = 6000 вместо 10000 — шум интервала ≈ 2 % ширины
            if abs(lo - r["lo90"]) > tol or abs(hi - r["hi90"]) > tol or abs((bd >= 0).mean() - r["p_boot"]) > 0.02:
                bad.append("%s: бутстрап 90 %% / p" % tag)
    fam = st[(st["kind"] == "main") & (st["window"] == "M")]
    if len(fam):
        p = np.array([dmp[i] for i in fam.index])
        for col, N, sel in (("p_holm_m", len(fam), slice(None)), ("p_holm_N", n_key, slice(None))):
            if np.abs(holm(p, N)[sel] - fam[col].to_numpy()).max() > 1e-6:
                bad.append("Холм %s (N = %d)" % (col, N))
        if not (fam["n_holm"] == n_key).all() or not (fam["m_family"] == len(fam)).all():
            bad.append("n_holm ≠ ключу %d / m_family ≠ числу строк семейства" % n_key)
        w = fam[fam["hypothesis"].isin(["H-P1", "H-P2"])]
        if np.abs(holm(np.array([dmp[i] for i in w.index]), 2) - w["p_holm_wave"].to_numpy()).max() > 1e-6:
            bad.append("Холм волны m = 2")
    return bad


def key_n() -> int:
    return json.loads(CKPT.read_text())["S.W5.P.registered"]["n"]


def check_report(text: str, st) -> list:
    qs = set(np.round(np.concatenate([st["qlike_h"], st["qlike_b"]]), 6))
    return ["число %s не из таблицы" % t for t in re.findall(r"0[.,]2\d{5}", text) if round(float(t.replace(",", ".")), 6) not in qs and round(float(t.replace(",", ".")) + 1e-6, 6) not in qs and round(float(t.replace(",", ".")) - 1e-6, 6) not in qs]


# ───────── (1) пересчёт ─────────
def test_recalc_qlike_delta_dm_boot_holm_all_rows_from_parquet():
    y, tp, F = data()
    st = stats()
    assert len(st) == 37 and key_n() == 1022
    assert check_stats(st, y, tp, F, key_n()) == []


def test_sources_f_equals_rck_dates_and_rv_bitwise():
    y, tp, F = data()
    for k in ("W5-P1", "W5-P2", "W5-P1s", "W5-P1e"):
        df = pd.read_parquet(H / ("W5/P/%s.parquet" % k))
        assert len(df) == 2198 and np.array_equal(df["rv"].to_numpy(), y) and (pd.DatetimeIndex(df["t_plus"]) == tp).all() and np.isfinite(df["F"]).all() and (df["F"] > 0).all()


# ───────── (2) P2 — независимое переобучение ─────────
def own_walk(D, form="quad", clip=True, z="main", fixed_k=False):
    """Своя реализация P2: расширяющийся пул t⁺ ≤ D, z̃ по T, гребень ln U (σ const, штраф 1e-3), h = μ + σ²/2, k_T, обрезка. -> ln A."""
    d, tp, rv, F0 = D["d"], D["tp"], D["rv"], D["F0"]
    mask, Z = D["masks"][z], D["Z"][z]
    mo = pd.DatetimeIndex(d).year * 12 + pd.DatetimeIndex(d).month
    starts = [0] + [i for i in range(1, len(d)) if mo[i] != mo[i - 1]] + [len(d)]
    lnA = np.zeros(len(d))
    for a, b in zip(starts, starts[1:]):
        P = np.where(tp <= d[a])[0]
        if len(P) < 630:
            continue
        T, R = P[~mask[P]], np.arange(a, b)
        ok = ~mask[R]
        mu, sd = Z[T].mean(0), Z[T].std(0, ddof=1)
        f = lambda A: np.clip((A - mu) / sd, -4, 4)  # noqa: E731
        mk = (lambda X: np.hstack([np.ones((len(X), 1)), f(X), f(X) ** 2])) if form == "quad" else (lambda X: np.hstack([np.ones((len(X), 1)), f(X)]))
        QT, QR = mk(Z[T]), mk(Z[R[ok]])
        U = rv[T] / F0[T]
        if form == "const":
            lnA[R[ok]] = np.log(U.mean())
            continue
        bb, s = V.ref_dist(QT, np.log(U), V.LAM)
        hT, hR = QT @ bb + 0.5 * np.exp(2 * s), QR @ bb + 0.5 * np.exp(2 * s)
        k = np.log(np.mean(U * np.exp(-hT)))
        lnA[R[ok]] = k + (np.clip(hR, hT.min(), hT.max()) if clip else hR)
    return lnA


@functools.lru_cache(None)
def own():
    D = V.base()
    return {k: own_walk(D, **kw) for k, kw in (("p2", {}), ("noclip", dict(clip=False)), ("lin", dict(form="lin")), ("shift", dict(z="shift")), ("const", dict(form="const")))}


def qlike_on(lnA, D, m=None):
    F = D["F0"] * np.exp(lnA)
    return float(np.mean(ql(D["rv"], F))) if m is None else float(np.mean(ql(D["rv"][m], F[m])))


def test_p2_independent_refit_reproduces_parquet_and_gain_not_from_clip_or_calibration():
    D = V.base()
    y, tp, F = data()
    o = own()
    gap = np.abs(np.log(D["F0"] * np.exp(o["p2"])) - np.log(F["W5-P2"]))
    assert gap.max() < 1e-4, "свой P2 ≠ parquet: max |Δ ln F| %.2e" % gap.max()
    q = {k: qlike_on(v, D) for k, v in o.items()}
    q0 = float(np.mean(ql(y, D["F0"])))
    pr = lambda k: 100 * (q[k] / q0 - 1)  # noqa: E731
    print("P2 свой: max|ln F − parquet| %.2e; Δ к S-RCK, %%: P2 %.3f, без обрезки %.3f, линейное μ %.3f, сдвиг 252 %.3f, константа (K1d) %.3f" % (gap.max(), pr("p2"), pr("noclip"), pr("lin"), pr("shift"), pr("const")))
    assert abs(pr("noclip") - pr("p2")) < 0.3, "выигрыш P2 держится на обрезке h"
    assert pr("const") > 0 > pr("p2"), "калибровка уровня одна не даёт выигрыша P2"
    assert pr("shift") > pr("p2") + 1.0, "контроль со сдвигом даёт тот же выигрыш — не от состояния"


def test_p2_gain_is_one_day_2022_02_24_and_year_2022():
    """Находка: Δ(P2 | S-RCK) = −2,05 % — на 81 % один день (24.02.2022, RV в 2671 раз выше медианы); без него −0,39 %, P2 против K1 −0,04 %."""
    y, tp, F = data()
    i = int(np.where(tp == pd.Timestamp("2022-02-24"))[0][0])
    keep = np.arange(len(y)) != i
    lh, lb, lk = ql(y, F["W5-P2"]), ql(y, F["S-RCK"]), ql(y, F["W3-K1"])
    full, wo = 100 * (lh - lb).mean() / lb.mean(), 100 * (lh - lb)[keep].mean() / lb[keep].mean()
    assert -2.1 < full < -2.0 and -0.5 < wo < -0.3 and abs(100 * (lh - lk)[keep].mean() / lk[keep].mean()) < 0.1
    yr = pd.Series(lh - lb).groupby(tp.year).sum() / lb.sum() * 100
    assert yr[2022] < -2.0 and yr.drop(2022).sum() > -0.2, "выигрыш не сосредоточен в 2022"


def test_p2_pit_on_battle_path_all_series_real_targets():
    V.a_pit(V.base())


# ───────── мутации MP12, MP16–MP18 на копиях таблицы ─────────
def _mut(st, how):
    s = st.copy()
    if how == "sign":
        s["delta_pct"] = -s["delta_pct"]
    elif how == "base_h":
        s["delta_pct"] = 100 * (s["qlike_h"] - s["qlike_b"]) / s["qlike_h"]
    elif how == "yearly":
        s["qlike_h"] = s["qlike_h"] * 1.0003
    elif how == "n7":
        s["n_holm"] = 7
    elif how == "holm_n7":
        s["p_holm_N"] = np.minimum(1.0, s["p_dm"] * 7)
    elif how == "p_wave":
        s["p_holm_wave"] = s["p_dm"]
    return s


@pytest.mark.parametrize("how", ["sign", "base_h", "yearly", "n7", "holm_n7", "p_wave"], ids=["MP12a_znak", "MP12b_baza_modeli", "MP17_qlike_ne_srednee_dnej", "MP16a_N_ravno_stroki", "MP16b_holm_N7", "MP16c_holm_volny_syroj"])
def test_mutations_mp12_mp16_mp17_caught(how):
    y, tp, F = data()
    st = stats()
    assert check_stats(st, y, tp, F, key_n(), boot=False) == []
    assert check_stats(_mut(st, how), y, tp, F, key_n(), boot=False) != []


def test_mp17_yearly_mean_differs_from_daily_mean_and_table_uses_daily():
    y, tp, F = data()
    st = stats()
    r = st[(st["window"] == "M") & (st["series"] == "W5-P1")].iloc[0]
    yr = pd.Series(ql(y, F["W5-P1"])).groupby(tp.year).mean().mean()
    assert abs(yr - r["qlike_h"]) > 1e-4 and abs(ql(y, F["W5-P1"]).mean() - r["qlike_h"]) < 1e-9


def test_mp18_report_numbers_substitution_caught():
    st = stats()
    good = "QLIKE P2 %.6f, S-RCK %.6f" % (st["qlike_h"].iloc[0], st["qlike_b"].iloc[0])
    assert check_report(good, st) == [] and check_report(good.replace("0.2", "0.3", 1), st) == []
    bad = "QLIKE P2 0.210616 и 0.219999"
    assert check_report(bad, st) != []
    rep = DOC / "REPORT.md"
    if rep.exists():
        assert check_report(rep.read_text(), st) == []
