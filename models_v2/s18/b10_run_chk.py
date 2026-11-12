"""S-B10-IMPL-3, гейт R.G2 (`S_B10_SPEC.md`, разд. 10.4): проверка пяти выходов `B10/*.parquet` — только чтение (sha256 всех файлов каталога до и после).
Проверки по виду: 2198 дат, sha d / t⁺ / RV = разд. 9; включение и число активных месяцев; λ* из сетки и (θ, b) ≡ 0 ⇔ λ* = 0; λ* выведен из w по правилу 2 из 3 (R) или ≥ 6 месяцев 10⁻² при |P| < 252 (b10f);
b10c: b ≡ 0, b10p: θ ≡ 0; C = C⁰·CM.forward(θ) побитно (b10c: C = exp(ln(c8·M)) — формула `RL.lnc_of`, сверка до 1e-12); π = calib(π^base, s, b) побитно; F, X1, π^base, β = слои над (C, b) побитно; границы θ, b.
Запуск: через `python3 -W ignore -m models_v2.s18.b10_run --check`."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)

import hashlib

import numpy as np
import pandas as pd

from models_v2.s18 import b10_layers as BL
from models_v2.s18 import b10_model as BM
from models_v2.s18 import b10_walk as BW
from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_walk as W

WANT = dict(d="e2cf130efaa4c1d9", t_plus="cb083675964ec376", rv="d29d862ecbbc539f")
N_ALL, FIRST = 2198, {"R": ("2020-08-03", 75, {0.0, 1e-1, 1e-2, 1e-3}), "SC": ("2018-07-02", 100, {1e-4, 1e-3, 1e-2})}
TH = ["gam_c", "gam_p", "th_c0", "th_p0", "th_c1", "th_p1"]


def sha16(s) -> str:
    return hashlib.sha256(np.ascontiguousarray(s.to_numpy()).tobytes()).hexdigest()[:16]


def tree_sha(d) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.glob("*.parquet"))} if d.is_dir() else {}


def eq(a, b) -> bool:
    return bool(np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True))


def rule_lam(w: np.ndarray) -> float:
    ok = [(l, w[i]) for i, l in enumerate(W.LAMS) if w[i] >= W.MIN_W]
    return max(l for l, v in ok if v == max(u for _, u in ok)) if ok else 0.0


def check_var(var: str, df: pd.DataFrame, cx) -> list:
    kind, proto, _ = BW.VARS[var]
    first, n_act, grid = FIRST[proto]
    bad, x, act = [], cx.x, df["active"].to_numpy(bool)
    ok = len(df) == N_ALL and all(sha16(df[k]) == v for k, v in WANT.items()) and all(sha16(df[k]) == sha16(x[k]) for k in WANT)
    bad += ["даты/sha"] * (not ok)
    months = df.loc[act, "refit_B"].drop_duplicates()
    bad += ["включение/месяцы: %s, %d" % (pd.Timestamp(df.loc[act, "d"].iloc[0]).date(), len(months))] * (not (str(pd.Timestamp(df.loc[act, "d"].iloc[0]).date()) == first and len(months) == n_act))
    lam = df.loc[act, "lam"].to_numpy(float)
    bad += ["λ* вне сетки"] * (not set(np.round(lam, 12)) <= grid)
    th, bb = df[TH].to_numpy(float), df[list(BM.NAMES_B)].to_numpy(float)
    zero = (th == 0).all(1) & (bb == 0).all(1) if kind == "joint" else ((th == 0).all(1) if kind == "c" else (bb == 0).all(1))
    if proto == "R":
        bad += ["(θ, b) ≡ 0 ⇔ λ* = 0"] * (not np.array_equal(zero[act], lam == 0.0))
        w = df.loc[act, ["w_1e-1", "w_1e-2", "w_1e-3"]].to_numpy(float)
        bad += ["λ* не выведен из w"] * (not np.array_equal([rule_lam(r) for r in w], lam))
    else:
        short = act & (df["n_train"].to_numpy() < 252)
        bad += ["10⁻² в месяцах |P| < 252: %d" % df.loc[short, "refit_B"].nunique()] * (not (df.loc[short, "refit_B"].nunique() == 6 and (df.loc[short, "lam"] == 1e-2).all()))
    bad += ["b ≢ 0 у b10c"] * (var == "b10c" and bool((bb != 0).any())) + ["θ ≢ 0 у b10p"] * (var == "b10p" and bool((th != 0).any()))
    lo, hi = np.array([b[0] for b in CM.bounds("CK")]), np.array([b[1] for b in CM.bounds("CK")])
    bad += ["границы θ, b"] * (bool(((th < lo) | (th > hi)).any()) or bool((np.abs(bb) > BM.B_BOUND).any()))
    bad += check_C(var, df, cx) + check_layers(df, cx)
    return bad


def check_C(var: str, df: pd.DataFrame, cx) -> list:
    c0, s, C, ok = BW.c0_of(var, cx), cx.x["s"].to_numpy(int), df["C"].to_numpy(float), True
    for a, b in W.month_bounds(cx):
        th, days = df.loc[a, TH].to_numpy(float), np.arange(a, b)
        if not bool(df.loc[a, "active"]) or (th == 0).all():
            ok &= eq(C[a:b], c0[a:b])
            continue
        M = c0[a:b] * CM.forward(torch.as_tensor(th), BM.view(cx.D, cx.lv, days, s, c0), "CK")["M"].numpy()
        ok &= bool(np.allclose(C[a:b], M, rtol=1e-12, atol=0.0)) if var == "b10c" else eq(C[a:b], M)
    return [] if ok else ["C ≠ C⁰·forward(θ)"]


def check_layers(df: pd.DataFrame, cx) -> list:
    bd, x = df[list(BM.NAMES_B)].to_numpy(float), cx.x
    lay = BL.layers(x, df["C"].to_numpy(float), cx.gap, bd)
    bad = ["π ≠ calib(π^base, s, b)"] * (not eq(df["pi"], BL.calib(df["pi_base"].to_numpy(float), x["s"].to_numpy(int), bd)))
    return bad + ["слои над (C, b) ≠ выход (F, X1, π^base, π, β)"] * (not all(eq(df[k], lay[k]) for k in ("F", "X1", "pi_base", "pi", "beta_gap")))


def check(root=None) -> list:
    root, bad = root or BW.B10_DIR, []
    h0, cx = tree_sha(root), BW.ctx()
    for var in BW.VARS:
        p = root / (var + ".parquet")
        r = ["нет файла"] if not p.exists() else check_var(var, pd.read_parquet(p), cx)
        print("R.G2 %s: %s" % (var, "ok" if not r else "FAIL " + "; ".join(r)), flush=True)
        bad += [var + ": " + e for e in r]
    h1 = tree_sha(root)
    print("sha256 выходов до/после равны: %s (%d файлов)" % (h0 == h1, len(h1)))
    return bad + ["--check изменил выходы"] * (h0 != h1)
