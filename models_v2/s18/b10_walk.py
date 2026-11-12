"""S-B10-IMPL-2 (Ж-260; `S_B10_SPEC.md`, разд. 3–5, 10.3): последовательный помесячный проход Б10 с собственным PIT-состоянием доверия. Только расчёт и проверки; файлов в `data/regen/` нет (запись — лист IMPL-3).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Гипотеза выбрана после просмотра S-R, S-L, S-Z, S-RCD; не OOS.
Месяц D (106 месяцев, `x1_ya_walk.month_starts`): состояние = `b10_layers.layers` над выпущенным префиксом (дни ≥ D — заполнитель C⁰, b = 0); протоколы "R" и "SC" — `b10_walk_m`;
вид "c" — `r_walk.fit_month` с Ctx собственного состояния; `state="archive"` (только b10c, проверка Н1) — `r_walk.walk_variant("rck")` без изменений.
Публичное API: `VARS`, `IDS`, `ctx()`, `c0_of`, `lv_of`, `fit_at(var, cx, a, b, C, Bd, force_zero)`, `walk(var, positions, work, state, force_zero) -> [(a, b, dict)]` (positions — позиции месяцев; месяцы раньше max(positions) считаются, но не возвращаются),
`assemble(var, parts, cx=None) -> DataFrame`, `restarts_of(var, parts)`, `status(root) -> str`, `code_key()`. Запуск: `python3 -W ignore -m models_v2.s18.b10_walk --check-nest | --check-state | --check-pit | --status`."""
from __future__ import annotations

import hashlib
import pickle
import sys
import time
from pathlib import Path

import torch  # noqa: F401  (первым: потоки torch до lightgbm / xgboost, класс № 152)

import numpy as np
import pandas as pd

from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import b10_layers as BL
from models_v2.s18 import b10_model as BM
from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as W
from models_v2.s18.b10_walk_m import NAN, fit_set, lnf_of, month_r, month_sc, zero_res  # noqa: F401  (API: fit_set, lnf_of)
from models_v2.s18.r_walk_ctx import Ctx, make_ctx

VARS = {"b10": ("joint", "R", "cfg8"), "b10p": ("pi", "R", "cfg8"), "b10f": ("joint", "SC", "cfg8"), "b10c": ("c", "R", "cfg8"), "b10s": ("pi", "R", "rck")}
IDS = {"b10": "S-B10", "b10p": "S-B10P", "b10f": "S-B10F", "b10c": "S-B10C", "b10s": "S-B10S"}
ROOT, VK, N_MONTHS = Path(__file__).resolve().parents[2], ("1e-4", "1e-3", "1e-2"), 106
B10_DIR = ROOT / "data/regen/harj_struct/B10"
_C: dict = {}


def ctx() -> Ctx:
    if "ctx" not in _C:
        _C["ctx"] = make_ctx("CK")
    return _C["ctx"]


def c0_of(var: str, cx: Ctx) -> np.ndarray:
    """C⁰ вида: cfg8 или (у b10s) выпущенный `rck.C` — читается, не переобучается."""
    if VARS[var][2] == "cfg8":
        return cx.x["C"].to_numpy(float)
    if "rck" not in _C:
        _C["rck"] = pd.read_parquet(W.R_DIR / "rck.parquet", columns=["d", "C"])
    r = _C["rck"]
    if not (pd.DatetimeIndex(r["d"]) == pd.DatetimeIndex(cx.x["d"])).all():
        raise SystemExit("rck.parquet и окно M: даты расходятся")
    return r["C"].to_numpy(float)


def lv_of(cx: Ctx, c0, a: int, C, Bd):
    """Собственное состояние на месяц D = позиция a: слои над выпущенным префиксом; дни ≥ D — заполнитель C⁰, b = 0 (на дни < D не влияет)."""
    Cp, Bp = np.asarray(C, float).copy(), np.asarray(Bd, float).copy()
    Cp[a:], Bp[a:] = np.asarray(c0, float)[a:], 0.0
    return BL.state(BL.layers(cx.x, Cp, cx.gap, Bp), cx.gap)


def fit_at(var: str, cx: Ctx, a: int, b: int, C, Bd, force_zero: bool = False) -> dict:
    """Результат месяца D (позиция a): C — выпущенные C дней < a, Bd — b по дням (n, 2). force_zero — (θ, b) ≡ 0 во всех активных месяцах (λ* = 0)."""
    kind, proto, _ = VARS[var]
    c0, xd = c0_of(var, cx), pd.DatetimeIndex(cx.x["d"])
    P = YA.closed_pool(pd.DatetimeIndex(cx.x["t_plus"]), xd, xd[a]) if proto == "SC" else RL.pool_of("CK", cx.D, cx.x, a)
    if not (xd[a] >= YA.ACTIVATION if proto == "SC" else len(P) >= W.MIN_POOL):
        return zero_res(P, c0[a:b], False, proto)
    if force_zero:
        return {**zero_res(P, c0[a:b], True, proto), "lam": 0.0}
    lv, days = lv_of(cx, c0, a, C, Bd), np.arange(a, b)
    if kind == "c":
        r = W.fit_month(Ctx("CK", cx.D, lv, cx.x, cx.gap), P, days, c0[a:b], "R", "blocks")
        return {**zero_res(P, c0[a:b], True), **r}
    s = cx.x["s"].to_numpy(int)
    vw = lambda sel: BM.view(cx.D, lv, sel, s, c0)
    return (month_sc if proto == "SC" else month_r)(kind, vw, P, days, c0[a:b])


def code_key() -> str:
    h, m = hashlib.sha256(), ROOT / "models_v2"
    for p in ("s18/b10_walk", "s18/b10_walk_m", "s18/b10_model", "s18/b10_layers", "s18/r_loss", "s18/r_walk", "s18/r_walk_ctx", "s18/cm_model", "s18/cm_walk", "s18/cm_layers",
              "s15/de_e1_state", "s16/x1_w5_gap", "s16/x1_ya_walk", "s11/v4_ntp_state"):
        h.update((m / (p + ".py")).read_bytes())
    return h.hexdigest()[:12]


def walk(var: str, positions=None, work=None, state: str = "own", force_zero: bool = False, cx: Ctx = None) -> list:
    cx = cx or ctx()
    if state == "archive":
        if var != "b10c" or force_zero:
            raise ValueError("state='archive' — только b10c (проверка Н1)")
        return W.walk_variant("rck", cx, positions, work)
    if VARS[var][1] == "SC":
        YA.check_activation(pd.DatetimeIndex(cx.x["d"]), pd.DatetimeIndex(cx.x["t_plus"]))
    c0 = c0_of(var, cx)
    C, Bd, out = c0.copy(), np.zeros((len(c0), 2)), []
    for a, b in W.month_bounds(cx):
        if positions is not None and a > max(positions):
            break
        f = None if work is None else Path(work) / ("m%03d.pkl" % a)
        if f is not None and f.exists():
            res = pickle.loads(f.read_bytes())
        else:
            t0, res = time.time(), fit_at(var, cx, a, b, C, Bd, force_zero)
            if f is not None:
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(pickle.dumps(res))
            print("%s %s: пар %d, λ %s, %.1f с" % (var, pd.Timestamp(cx.x["d"].iloc[a]).date(), res["n_train"], res["lam"], time.time() - t0), flush=True)
        C[a:b], Bd[a:b] = res["C"], res["b"]
        if positions is None or a in positions:
            out.append((a, b, res))
    return out


def assemble(var: str, parts: list, cx: Ctx = None) -> pd.DataFrame:
    cx = cx or ctx()
    x, n, c0 = cx.x, len(cx.x), c0_of(var, cx)
    col = {k: np.full(n, NAN) for k in ("lam", "c", "m", "om_0", "om_1", "spread")}
    w, G, val, th, bd = np.full((n, 3), NAN), np.full((n, 9), NAN), np.full((n, 3), NAN), np.zeros((n, CM.NP)), np.zeros((n, 2))
    C, ntr, act, rr = c0.copy(), np.zeros(n, int), np.zeros(n, bool), np.full(n, np.datetime64("NaT"), "datetime64[ns]")
    for a, b, r in parts:
        C[a:b], ntr[a:b], act[a:b], th[a:b], bd[a:b], rr[a:b] = r["C"], r["n_train"], r["active"], r["theta"], r["b"], np.datetime64(x["d"].iloc[a])
        w[a:b], G[a:b], val[a:b] = np.asarray(r["w"], float), r["G"].ravel(), r["val"]
        for k, v in (("lam", r["lam"]), ("c", r["c"]), ("m", r["m"]), ("om_0", r["om"][0]), ("om_1", r["om"][1]), ("spread", r["spread"])):
            col[k][a:b] = v
    lay = BL.layers(x, C, cx.gap, bd)
    df = lay.drop(columns=["B"]).assign(cfg8=x["C"].to_numpy(float), refit_B=rr, active=act, lam=col["lam"])
    df = df[["d", "t_plus", "rv", "cfg8", "C", "pi_base", "pi", "X1", "F", "beta_gap", "refit_date", "refit_B", "active", "lam"]]
    for i, k in enumerate(W.LK):
        df["w_" + k] = w[:, i]
    for i, k in enumerate(W.LK):
        for j in range(W.NB):
            df["G_%s_b%d" % (k, j + 1)] = G[:, i * W.NB + j]
    for k in ("c", "m"):
        df[k] = col[k]
    df["n_train"] = ntr
    for k in ("om_0", "om_1", "spread"):
        df[k] = col[k]
    if VARS[var][1] == "SC":
        for i, k in enumerate(VK):
            df["val_" + k] = val[:, i]
    return pd.concat([df, pd.DataFrame(th, columns=list(CM.NAMES["CK"])), pd.DataFrame(bd, columns=list(BM.NAMES_B))], axis=1)


def restarts_of(var: str, parts: list) -> pd.DataFrame:
    x, rows = ctx().x, []
    for a, _, r in parts:
        rows += [[var, pd.Timestamp(x["d"].iloc[a]), rr, L, *th, *b] for rr, L, th, b in r["runs"]]
    return pd.DataFrame(rows, columns=["var", "refit_B", "r", "L", *CM.NAMES["CK"], *BM.NAMES_B])


def status(root=None) -> str:
    """Завершённые месяцы по видам из `_part/` (только чтение)."""
    root, key, out = Path(root) if root else B10_DIR / "_part", code_key(), []
    for var in VARS:
        fs = sorted((root / ("%s_%s" % (var, key))).glob("m*.pkl"))
        act = sum(bool(pickle.loads(f.read_bytes())["active"]) for f in fs)
        out.append("%s: месяцев %d из %d, активных %d" % (IDS[var], len(fs), N_MONTHS, act))
    return "\n".join(out)


if __name__ == "__main__":
    if "--status" in sys.argv:
        print(status())
        sys.exit(0)
    from models_v2.s18 import b10_walk_chk as K
    sys.exit(K.main(sys.argv[1:]))
