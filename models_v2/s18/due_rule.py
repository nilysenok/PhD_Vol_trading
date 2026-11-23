"""UE (Ж-307; `docs/otchety/harj_struct/DRE/UE/CARD.md` разд. 2–4, 11): RG-e, повышенный на вчерашнюю недооценку обоих прогнозов, RG·exp(β̂ z) — путь выпуска, ряды UE-x, UE-c, UE-k.
Статус: разведочный пилот на изученной истории (2198 дат t⁺, 24.02.2022 входит); гипотеза после просмотра Ж-306, RG выбран после просмотра Ж-304; не подтверждение.
Не импортирует `due_syn*`, `due_eval*`, `due_doc`, `dre_dx*`, `dre_orc*`, `drg_syn*`, `drg_eval*`; `wdr_walk`, `wk_syn` — только лениво в ветке `check` (синтетика, без реальной RV).
Публичное API (все функции — на массивах, одни и те же для `--run` и синтетики):
- `xd(d, tp, rv, W9, DRe, L=None) -> dict(x, k, rv_d, den)`: k, rv_d — `drg_rule.labels`; den = max(W9_k, DRe_k) — прогнозы НА СЕССИЮ d_i (пара k, t⁺_k = d_i);
  x = max(0, ln(rv_d/den)); нет пары / пропуск RV_d → NaN.
- `zx(xT, xR) -> dict(zT, zR, m, s, cap, zmax, low_would_bind)`: m, s = mean, sd (ddof 1) по T; cap = m + 4 s; z = min(x, cap)/s (без центрирования); строки R — ещё min(·, max_T z); s = 0 → месяц без входа.
- `fit_beta(zT, UT)`, `fit_c(UT)`: `wq_model.fit_point` (λ_L = 0,25), затем max(0, ·).
- `walk(xdf, tp, x, U, pool=None, beta_of=None, c_of=None) -> [(a, b, res)]`: первый торговый день месяца, пул `r_loss.pool_of("CK")` (t⁺ ≤ D), ≥ 630; пара с t⁺ > D — отказ; beta_of(zT, UT, a), c_of(UT, a) — подмены только для вложения.
- `assemble(parts, RG, W9, DRe, x, n) -> {"UE-x", "UE-c", "UE-k": DataFrame}` (без колонок d, t_plus, rv, k_d, den); `build(d, tp, rv, W9, DRe, RG, beta_of=None, c_of=None, pool=None)` — полные ряды (колонки `COLS`).
  Ветки копируют RG побитно (не умножение на e⁰); не оценённые величины (coef, s_T, cap_T, z_max, z) — NaN.
- `series_bad(fr, ref)`, `real_bad(fr)`; `Paths(root)`, `load(ps)`, `require(ps)`, `run(root, data, store)`, `check(root, data)`; CLI: python3 -W ignore -m models_v2.s18.due_rule --run | --check."""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import drg_rule as GR
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import wk_model as M
from models_v2.s18 import wq_model as QM

V, KEY = "due-series-1", "S.UE.registered"
LAM_L, ZCLIP, N_D = 0.25, M.ZCLIP, 2198
IDS = ("UE-x", "UE-c", "UE-k")
COLS = ("d", "t_plus", "rv", "F", "RG", "W9", "DRe", "x", "z", "k_d", "den", "coef", "s_T", "cap_T", "z_max", "n_pool", "n_train", "active", "refit", "src")
SRC_OK = {"UE-x": {"RG", "UE"}, "UE-c": {"RG", "UE"}, "UE-k": {"RG", "UE", "cap"}}
ROOT = Path(__file__).resolve().parents[2]
INPUTS = {
    "rck": ("data/regen/harj_struct/R/rck.parquet", "97d6fff21834f09ef49a1fb92a396f2abc4a588979ca5e474d9daed65a51eb81"),
    "W9": ("data/regen/harj_struct/W9/X/W9-U1n.parquet", "4e62699af63a764038a6659007b06ba20f4f5b9a95138272fb9bc4254eb42313"),
    "DRe": ("data/regen/harj_struct/W15/DR/W15-DRe.parquet", "dcc859704b29308d52bb50a19c1118947a5de47d3357dcdb2a12486a139c4b48"),
    "RGe": ("data/regen/harj_struct/DRE/RG/RG-e.parquet", "f841590be69677387fb20ed69c07baa554f4568366299ea8537fd782802de79e"),
}
RG_DOC = ("docs/otchety/harj_struct/DRE/RG/RG_SERIES.json", "4be4a1a8d84c7380bc41b1096b2c0b48a7f5dd806cf8dd01de030df9f91bf972")
sha, _ns, _beq = GR.sha, GR._ns, GR._beq


class Paths:
    def __init__(self, root=None):
        r = self.root = Path(root or os.environ.get("W1_ROOT") or ROOT)
        self.ckpt, self.trials = r / "docs/otchety/harj_x1/CHECKPOINT.json", r / "docs/otchety/harj_x1/ALL_TRIALS.csv"
        self.doc, self.out = r / "docs/otchety/harj_struct/DRE/UE", r / "data/regen/harj_struct/DRE/UE"
        self.reg, self.admit, self.passport = self.doc / "REG.json", self.doc / "ADMIT.json", self.doc / "UE_SERIES.json"
        self.inp, self.rgdoc = {k: r / v[0] for k, v in INPUTS.items()}, r / RG_DOC[0]
        self.series = {i: self.out / (i + ".parquet") for i in IDS}


def _feq(a, b) -> bool:
    """Побитно, NaN на тех же местах (полезная нагрузка NaN не сравнивается)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind != "f" and b.dtype.kind != "f":
        return _beq(a, b)
    a, b = a.astype(np.float64), b.astype(np.float64)
    na, nb = np.isnan(a), np.isnan(b)
    return bool(np.array_equal(na, nb) and _beq(a[~na], b[~nb]))


def xd(d, tp, rv, W9, DRe, L=None) -> dict:
    d, tp, rv = _ns(d), _ns(tp), np.asarray(rv, np.float64)
    W9, DRe = np.asarray(W9, np.float64), np.asarray(DRe, np.float64)
    if not (W9.shape == DRe.shape == d.shape) or not all(np.isfinite(v).all() and (v > 0).all() for v in (W9, DRe)):
        raise SystemExit("xd: W9, DRe не той длины, не конечны или ≤ 0 — отказ (подстановок нет, Д4)")
    L = GR.labels(d, tp, rv) if L is None else L
    k, rv_d = L["k"], L["rv_d"]
    ok = np.isfinite(rv_d)
    if (rv_d[ok] <= 0).any():
        raise SystemExit("xd: RV_d ≤ 0 — отказ")
    kc = np.where(k >= 0, k, 0)
    den = np.where(k >= 0, np.maximum(W9[kc], DRe[kc]), np.nan)
    x = np.where(ok, np.maximum(0.0, np.log(np.where(ok, rv_d, 1.0) / np.where(ok, den, 1.0))), np.nan)
    return dict(x=x, k=k, rv_d=rv_d, den=den)


def zx(xT, xR) -> dict:
    xT, xR = np.asarray(xT, np.float64), np.asarray(xR, np.float64)
    if len(xT) < 2 or not (np.isfinite(xT).all() and np.isfinite(xR).all()):
        raise SystemExit("zx: пул < 2 пар или x не конечен — отказ")
    m, s = float(xT.mean()), float(xT.std(ddof=1))
    if not s > 0:
        return dict(zT=np.zeros(len(xT)), zR=np.zeros(len(xR)), m=m, s=0.0, cap=np.nan, zmax=np.nan, low_would_bind=False)
    cap = m + ZCLIP * s
    zT = np.minimum(xT, cap) / s
    zmax = float(zT.max())
    return dict(zT=zT, zR=np.minimum(np.minimum(xR, cap) / s, zmax), m=m, s=s, cap=cap, zmax=zmax, low_would_bind=bool(m - ZCLIP * s > 0 or zT.min() > 0))


def fit_beta(zT, UT) -> float:
    return max(0.0, float(QM.fit_point(np.asarray(zT, np.float64)[:, None], np.asarray(UT, np.float64), np.array([LAM_L]))[0]))


def fit_c(UT) -> float:
    UT = np.asarray(UT, np.float64)
    return max(0.0, float(QM.fit_point(np.ones((len(UT), 1)), UT, np.array([LAM_L]))[0]))


def walk(xdf, tp, x, U, pool=None, beta_of=None, c_of=None) -> list:
    d, tp, x, U = _ns(xdf["d"]), _ns(tp), np.asarray(x, np.float64), np.asarray(U, np.float64)
    n = len(d)
    if not (len(tp) == len(x) == len(U) == n):
        raise SystemExit("walk: длины d, t⁺, x, U не равны — отказ")
    pool = pool or (lambda a: RL.pool_of("CK", None, xdf, a))
    starts, out = YA.month_starts(xdf["d"]), []
    for a, b in zip(starts, starts[1:] + [n]):
        P = np.asarray(pool(a), int)
        if len(P) and tp[P].max() > d[a]:
            raise SystemExit("пул содержит пару с t⁺ > D — отказ")
        res = dict(active=len(P) >= RW.MIN_POOL, n=len(P), nT=0, beta=np.nan, c=np.nan, m=np.nan, s=np.nan, cap=np.nan, zmax=np.nan, low=False, zR=np.full(b - a, np.nan), refit=d[a])
        if res["active"]:
            T, R = P[np.isfinite(x[P])], np.arange(a, b)
            okR = np.isfinite(x[R])
            if not (np.isfinite(U[T]).all() and (U[T] > 0).all()):
                raise SystemExit("%s: цель U пула не конечна или ≤ 0 — отказ" % pd.Timestamp(d[a]).date())
            res["nT"] = len(T)
            if len(T):
                res["c"] = fit_c(U[T]) if c_of is None else float(c_of(U[T], a))
            if len(T) >= 2:
                Z = zx(x[T], x[R[okR]])
                res.update(m=Z["m"], s=Z["s"], cap=Z["cap"], zmax=Z["zmax"], low=Z["low_would_bind"])
                if Z["s"] > 0:
                    res["beta"] = fit_beta(Z["zT"], U[T]) if beta_of is None else float(beta_of(Z["zT"], U[T], a))
                    res["zR"][okR] = Z["zR"]
            if np.isinf([res["beta"], res["c"]]).any():
                raise SystemExit("%s: коэффициент не конечен — отказ" % pd.Timestamp(d[a]).date())
        out.append((a, b, res))
    return out


def assemble(parts, RG, W9, DRe, x, n) -> dict:
    RG, W9, DRe, x = (np.asarray(v, np.float64) for v in (RG, W9, DRe, x))
    if not parts or parts[0][0] != 0 or parts[-1][1] != n or any(p[1] != q[0] for p, q in zip(parts, parts[1:])):
        raise SystemExit("assemble: месяцы не покрывают строки 0…n подряд — отказ")
    f = {k: np.full(n, np.nan) for k in ("z", "beta", "c", "s_T", "cap_T", "z_max")}
    npool, ntr, act, ref = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, bool), np.empty(n, "datetime64[ns]")
    for a, b, r in parts:
        for k, v in (("z", r["zR"]), ("beta", r["beta"]), ("c", r["c"]), ("s_T", r["s"]), ("cap_T", r["cap"]), ("z_max", r["zmax"])):
            f[k][a:b] = v
        npool[a:b], ntr[a:b], act[a:b], ref[a:b] = r["n"], r["nT"], r["active"], r["refit"]
    h, fin = f["beta"] * f["z"], np.isfinite(x)
    upx = act & fin & (f["s_T"] > 0) & (h > 0)       # NaN-сравнения ложны: нет β̂ / z → RG копией
    upc = act & fin & (f["c"] > 0)
    cmax = np.maximum(W9, DRe)
    Fx = np.where(upx, RG * np.exp(np.where(upx, h, 0.0)), RG)
    Fc = np.where(upc, RG * np.exp(np.where(upc, f["c"], 0.0)), RG)
    Fk = np.where(upx, np.minimum(Fx, cmax), RG)
    srcs = {"UE-x": np.where(upx, "UE", "RG"), "UE-c": np.where(upc, "UE", "RG"), "UE-k": np.where(upx, np.where(Fx > cmax, "cap", "UE"), "RG")}
    out = {}
    for i, F, coef in (("UE-x", Fx, f["beta"]), ("UE-c", Fc, f["c"]), ("UE-k", Fk, f["beta"])):
        out[i] = pd.DataFrame({"F": F, "RG": RG, "W9": W9, "DRe": DRe, "x": x, "z": f["z"], "coef": coef, "s_T": f["s_T"], "cap_T": f["cap_T"], "z_max": f["z_max"],
                               "n_pool": npool, "n_train": ntr, "active": act, "refit": ref, "src": srcs[i].astype(object)})
    return out


def _core(d, tp, rv, W9, DRe, RG, X, pool=None, beta_of=None, c_of=None) -> dict:
    d, tp, rv = _ns(d), _ns(tp), np.asarray(rv, np.float64)
    W9, DRe, RG = (np.asarray(v, np.float64) for v in (W9, DRe, RG))
    if not (W9.shape == DRe.shape == RG.shape == d.shape == rv.shape) or not all(np.isfinite(v).all() and (v > 0).all() for v in (W9, DRe, RG)):
        raise SystemExit("build: ряды не той длины, не конечны или ≤ 0 — отказ (подстановок нет)")
    if not ((RG == W9) | (RG == DRe)).all():
        raise SystemExit("build: RG не равен W9 или DRe побитно — отказ (RG — копия одного из двух)")
    with np.errstate(invalid="ignore", divide="ignore"):
        U = rv / RG
    xdf = pd.DataFrame({"d": d, "t_plus": tp})
    parts = walk(xdf, tp, X["x"], U, pool, beta_of, c_of)
    fr = assemble(parts, RG, W9, DRe, X["x"], len(d))
    for f in fr.values():
        f["d"], f["t_plus"], f["rv"], f["k_d"], f["den"] = d, tp, rv, np.asarray(X["k"], np.int64), np.asarray(X["den"], np.float64)
    return {i: fr[i][list(COLS)] for i in IDS}


def build(d, tp, rv, W9, DRe, RG, beta_of=None, c_of=None, pool=None) -> dict:
    return _core(d, tp, rv, W9, DRe, RG, xd(d, tp, rv, W9, DRe), pool, beta_of, c_of)


def series_bad(fr: dict, ref: dict) -> list:
    """Побитная сверка рядов с источником (ref: d, tp, rv, W9, DRe, RG) и между собой; x, k_d, den — с пересчётом `xd`."""
    n, out = len(ref["d"]), []
    RG, W9, DRe = (np.asarray(ref[k], np.float64) for k in ("RG", "W9", "DRe"))
    for i in IDS:
        f = fr.get(i)
        if f is None or len(f) != n or list(f.columns) != list(COLS):
            out.append("%s: нет ряда, длина ≠ %d или колонки ≠ CARD разд. 4" % (i, n))
    if out:
        return out
    X = xd(ref["d"], ref["tp"], ref["rv"], W9, DRe)
    for i in IDS:
        f = fr[i]
        for c, v in (("d", _ns(ref["d"])), ("t_plus", _ns(ref["tp"])), ("rv", ref["rv"]), ("RG", RG), ("W9", W9), ("DRe", DRe), ("x", X["x"]), ("k_d", X["k"]), ("den", X["den"])):
            if not _feq(f[c].to_numpy(), v):
                out.append("%s: %s ≠ входу / пересчёту побитно" % (i, c))
        s, F = f["src"].to_numpy(object), f["F"].to_numpy(np.float64)
        if not set(s) <= SRC_OK[i] or not (np.isfinite(F).all() and (F > 0).all()):
            out.append("%s: src вне %s или F не конечен / ≤ 0" % (i, sorted(SRC_OK[i])))
            continue
        if not _beq(F[s == "RG"], RG[s == "RG"]):
            out.append("%s: F ≠ RG копии на строках src = RG" % i)
        m = s == "UE"
        e = RG * np.exp(np.where(m, f["coef"].to_numpy(np.float64) * (f["z"].to_numpy(np.float64) if i != "UE-c" else 1.0), 0.0))
        if i != "UE-k" and not _beq(F[m], e[m]):
            out.append("%s: F ≠ RG·exp(coef·z) (UE-c: RG·exp(coef)) на строках src = UE" % i)
    x, c, k = fr["UE-x"], fr["UE-c"], fr["UE-k"]
    cmax = np.maximum(W9, DRe)
    for col in ("z", "coef", "s_T", "cap_T", "z_max", "n_pool", "n_train", "active", "refit"):
        if not _feq(x[col].to_numpy(), k[col].to_numpy()):
            out.append("UE-k: %s ≠ UE-x (β̂ не переоценивается, строки те же)" % col)
    if not _feq(k["F"].to_numpy(), np.where(x["src"].to_numpy(object) == "RG", RG, np.minimum(x["F"].to_numpy(np.float64), cmax))):
        out.append("UE-k: F ≠ min(UE-x, max(W9, DRe)) / RG-копии")
    if ((x["src"] == "RG") & (c["src"] == "UE") & ~np.isfinite(c["x"])).any():
        out.append("UE-c: повышение на строке без конечного x")
    return out


def real_bad(fr: dict) -> list:
    """Факты реальной рамки (CARD разд. 2, 3 п. 2): 75 активных месяцев с 2020-08-03, 1548 строк выпуска с конечным x, ровно 2 строки без пары сессии."""
    f, out = fr["UE-x"], []
    nopair = sorted(str(pd.Timestamp(v).date()) for v in f.loc[f["k_d"] < 0, "d"])
    if nopair != ["2018-01-03", "2022-04-29"]:
        out.append("строки без пары сессии d: %s ≠ [2018-01-03, 2022-04-29]" % nopair)
    a = f[f["active"]]
    if len(a) == 0 or str(pd.Timestamp(a["refit"].iloc[0]).date()) != "2020-08-03" or a["refit"].nunique() != 75:
        out.append("активные месяцы: первый ≠ 2020-08-03 или число ≠ 75")
    if int(np.isfinite(a["x"]).sum()) != 1548:
        out.append("строк выпуска с конечным x: %d ≠ 1548" % int(np.isfinite(a["x"]).sum()))
    return out


def load(ps: Paths | None = None) -> dict:
    ps = ps or Paths()
    for k, p in ps.inp.items():
        if sha(p) != INPUTS[k][1]:
            raise SystemExit("%s: sha256 ≠ CARD разд. 4 — отказ" % INPUTS[k][0])
    if sha(ps.rgdoc) != RG_DOC[1]:
        raise SystemExit("%s: sha256 ≠ CARD разд. 4 — отказ" % RG_DOC[0])
    ser = json.loads(ps.rgdoc.read_text(encoding="utf-8")).get("sha256", {}).get("series", {})
    if ser.get("RG-e") != INPUTS["RGe"][1]:
        raise SystemExit("RG_SERIES.json: sha RG-e ≠ файлу — отказ")
    rk = pd.read_parquet(ps.inp["rck"], columns=["d", "t_plus", "rv"])
    d, tp, rv = _ns(rk["d"]), _ns(rk["t_plus"]), rk["rv"].to_numpy(np.float64)
    if len(d) != N_D:
        raise SystemExit("rck: %d строк ≠ %d — отказ" % (len(d), N_D))
    out = dict(d=d, tp=tp, rv=rv, shas={**{INPUTS[k][0]: sha(p) for k, p in ps.inp.items()}, RG_DOC[0]: sha(ps.rgdoc)})
    for k, name in (("W9", "W9"), ("DRe", "DRe"), ("RGe", "RG")):
        a = pd.read_parquet(ps.inp[k])
        if not (_beq(_ns(a["d"]), d) and _beq(_ns(a["t_plus"]), tp) and (k == "W9" or _beq(a["rv"].to_numpy(np.float64), rv))):
            raise SystemExit("%s: d, t_plus (и rv) ≠ rck побитно — отказ" % INPUTS[k][0])
        out[name] = a["F"].to_numpy(np.float64)
    if not _beq(GR.switch(GR.labels(d, tp, rv)["top"], out["DRe"], out["W9"])[0], out["RG"]):
        raise SystemExit("RG-e ≠ drg_rule.switch(метка, DRe, W9) побитно — отказ")
    return out


def require(ps: Paths | None = None) -> dict:
    """Сторож регистрации: id в ALL_TRIALS, ключ S.UE.registered (ids, reg_sha256 = sha REG.json), ADMIT.json admitted = true — до чтения рядов."""
    ps = ps or Paths()
    ids = set(pd.read_csv(ps.trials, comment="#", dtype=str, keep_default_na=False)["id"]) if ps.trials.exists() else set()
    miss = [i for i in IDS if i not in ids]
    k = json.loads(ps.ckpt.read_text(encoding="utf-8")).get(KEY) if ps.ckpt.exists() else None
    bad = ["нет в ALL_TRIALS.csv: %s" % miss] if miss else []
    if not (isinstance(k, dict) and sorted(k.get("ids", [])) == sorted(IDS) and k.get("reg_sha256") == sha(ps.reg) and ps.reg.exists()):
        bad.append("нет ключа %s с ids UE и reg_sha256 = sha REG.json" % KEY)
    try:
        ad = json.loads(ps.admit.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        ad = {}
    if ad.get("admitted") is not True:
        bad.append("нет ADMIT.json с admitted = true")
    elif isinstance(k, dict) and k.get("admit_sha256") != sha(ps.admit):
        bad.append("admit_sha256 ключа ≠ sha ADMIT.json")
    if bad:
        raise SystemExit("UE: " + "; ".join(bad) + " — счёт отказан (регистрация до прогона)")
    return k


def _same(df: pd.DataFrame, p: Path) -> bool:
    return p.exists() and df.equals(pd.read_parquet(p))


def run(root=None, data: dict | None = None, store: dict | None = None) -> dict:
    """require → load → сверка RV_d со складом wdr и фактов рамки → build → сверки → все проверки до первой записи → tmp + replace. `data`, `store` — подмена загрузчиков (проверки)."""
    ps = Paths(root)
    require(ps)
    D = data if data is not None else load(ps)
    fr = build(D["d"], D["tp"], D["rv"], D["W9"], D["DRe"], D["RG"])
    bad = series_bad(fr, D) + (real_bad(fr) if data is None else [])
    if data is None or store is not None:
        if store is None:
            from models_v2.s18 import wdr_data as WDD
            store = WDD.get()
        bad += GR.store_bad(D["d"], D["tp"], GR.labels(D["d"], D["tp"], D["rv"])["rv_d"], store)
    bad += [i + ": есть файл с иным содержимым — повторная запись отказана" for i in IDS if ps.series[i].exists() and not _same(fr[i], ps.series[i])]
    if bad:
        raise SystemExit("UE: " + "; ".join(bad) + " — запись отказана до первой записи")
    ps.out.mkdir(parents=True, exist_ok=True)
    new = [i for i in IDS if not ps.series[i].exists()]
    for i in new:
        fr[i].to_parquet(ps.series[i].with_name(ps.series[i].name + ".tmp"), index=False)
    for i in new:
        ps.series[i].with_name(ps.series[i].name + ".tmp").replace(ps.series[i])
    if new or not ps.passport.exists():
        pas = dict(v=V, time_local=dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), sha256=dict(series={i: sha(ps.series[i]) for i in IDS}, code=sha(Path(__file__)), inputs=D.get("shas", {})))
        tmp = ps.passport.with_name(ps.passport.name + ".tmp")
        tmp.write_text(json.dumps(pas, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ps.passport)
    f = fr["UE-x"]
    return dict(written=new, n_up=int((f["src"] == "UE").sum()), n_cap=int((fr["UE-k"]["src"] == "cap").sum()), n_up_c=int((fr["UE-c"]["src"] == "UE").sum()))


def _synthetic(seed: int = 49305) -> dict:
    """Нуль W0w над W9 (`wk_syn.null`): DRe^syn — `wdr_walk`, RG^syn — `drg_rule`; реальная RV t⁺ не используется (D['x']['rv'] не читается)."""
    from models_v2.s18 import wdr_walk as DW
    from models_v2.s18 import wk_syn as KS
    D = DW.syn_frame()
    Y = KS.null(D, seed)
    DRe = DW.assemble(KS.with_rv(D, Y), "wdre", DW.walk(KS.with_rv(D, Y), "wdre"))["F"].to_numpy(np.float64)
    return dict(d=D["d"], tp=D["tp"], rv=Y, W9=D["F0"], DRe=DRe, RG=GR.switch(GR.labels(D["d"], D["tp"], Y)["top"], DRe, D["F0"])[0])


def _snap(ps: Paths) -> dict:
    return {str(p): sha(p) for p in [ps.ckpt, ps.trials, ps.reg, ps.admit, ps.passport, ps.rgdoc, *ps.inp.values(), *ps.series.values()]}


def _nest_bad(D: dict) -> list:
    """Вложения (CARD разд. 3, 2 п. 9): β̂ = 0 и x ≡ 0 → UE-x, UE-k = RG; ĉ = 0 → UE-c = RG; пустой пул → все три = RG побитно на всех строках (UE-c при x ≡ 0 остаётся ĉ-повышением)."""
    X = xd(D["d"], D["tp"], D["rv"], D["W9"], D["DRe"])
    args, out = (D["d"], D["tp"], D["rv"], D["W9"], D["DRe"], D["RG"]), []
    cases = (("β̂ = 0", build(*args, beta_of=lambda z, u, a: 0.0), ("UE-x", "UE-k")), ("ĉ = 0", build(*args, c_of=lambda u, a: 0.0), ("UE-c",)),
             ("x ≡ 0", _core(*args, dict(X, x=np.zeros(len(D["d"])))), ("UE-x", "UE-k")),("пустой пул", build(*args, pool=lambda a: np.array([], int)), IDS))
    for nm, fr, ids in cases:
        out += ["вложение %s: %s ≠ RG побитно" % (nm, i) for i in ids if not _beq(fr[i]["F"].to_numpy(np.float64), D["RG"])]
    return out


def check(root=None, data: dict | None = None) -> list:
    """Только читает: ряды есть — пересчёт и равенство файлам; нет — синтетика W0w seed 49305, два вызова build побитно равны, вложения. Снимок файлов до и после."""
    ps = Paths(root)
    before, bad = _snap(ps), []
    have = [i for i in IDS if ps.series[i].exists()]
    if have and len(have) < len(IDS):
        bad.append("есть только ряды %s из %s" % (have, list(IDS)))
    else:
        D = data if data is not None else (load(ps) if have else _synthetic())
        a, b = build(D["d"], D["tp"], D["rv"], D["W9"], D["DRe"], D["RG"]), build(D["d"], D["tp"], D["rv"], D["W9"], D["DRe"], D["RG"])
        bad += series_bad(a, D) + ["два вызова build: %s.%s различны" % (i, c) for i in IDS for c in COLS if not _feq(a[i][c].to_numpy(), b[i][c].to_numpy())]
        bad += ["%s: файл ≠ пересчёту" % i for i in IDS if have and not _same(a[i], ps.series[i])] + _nest_bad(D)
    return bad + (["проверка не только читает: %s изменён" % k for k, v in _snap(ps).items() if before[k] != v])


def main(a: list) -> int:
    if a == ["--run"]:
        r = run()
        print("записано: %s; повышений UE-x %d (из них под потолком max(W9, DRe) %d), UE-c %d" % (", ".join(r["written"]) or "ничего (уже совпадает)", r["n_up"], r["n_cap"], r["n_up_c"]))
        return 0
    if a == ["--check"]:
        bad = check()
        print("\n".join(bad) or "OK: x, ряды UE-x/UE-c/UE-k, вложения; файлы не тронуты")
        return 1 if bad else 0
    print("использование: --run | --check")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
