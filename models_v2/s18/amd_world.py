"""AMD (Ж-269 п. 2; `docs/otchety/harj_struct/AMD_PLAN.md`, разд. 3.3, 7.1): мир синтетики К2 без чтения реальной RV t⁺.
Статус: DIAGNOSTIC. Окно M — колонки x1 (d, t_plus, M, C, s, pi, F, a0, a1) без rv; признаки — только колонки C-K; `am_walk.ctx`, `x1_w3_core.load`, `cm_layers.inputs` не используются.
Публичное API:
- `KINDS = ("AM", "AMT")`; `window() -> (x, gap, w5)`: окно M (архив + продолжение, n = 2198), gap^PIT, w5g (d, gap, beta, refit_date);
- `ctx(kind, y) -> Ctx`: как `am_walk.ctx` — rv := Y до `build_data` и слоёв, метки c_{t⁺}, p_{t⁺} = NaN, `RW.Ctx("CK", D, RL.level_arrays("CK", x=x, w5=w5), x, gap)`;
- `world() -> dict` (lnf0, pi, act, n_pool, cs, d): Y-независимые входы; `lnM(kind, th)`; `y_of(scen, r)`: Y сценария "mem" (θ* = (1, 1, 0, 0, k, k), k = 0) или "null" (F⁰) × `am_syn.noise_of(r)`; `g_s0()` = `A.g_s.0` побитно.
Запуск: `python3 -W ignore -m models_v2.s18.amd_world --check-guard | --check-world` (только чтение)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
from models_v2.s18 import amd_guard as G

G.install()     # первой строкой входа, до любого чтения parquet

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w5_gap_cal as CAL
from models_v2.s18 import am_syn as AS
from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[2]
KINDS = ("AM", "AMT")
XCOLS = ["d", "t_plus", "M", "C", "s", "pi", "F", "a0", "a1"]
FCOLS = ["Hc", "Hp", "sc", "sp", "su", "c", "c_m", "p", "p_m"]
X1 = ("data/regen/harj_deep/E1/x1.parquet", "data/fwd/models/new/x1.parquet")
W5 = "data/regen/harj_x1/W5/w5g.parquet"
SYN_CSV = ROOT / "docs/otchety/harj_struct/S_AM_SYN.csv"
N, K_MEM, GS0 = 2198, 0.0, 0.0027506422160194213
_c: dict = {}


def window() -> tuple:
    if "win" not in _c:
        x = pd.concat([pd.read_parquet(ROOT / p, columns=XCOLS) for p in X1], ignore_index=True)
        x["d"], x["t_plus"] = pd.to_datetime(x["d"]), pd.to_datetime(x["t_plus"])
        x = x.sort_values("d").reset_index(drop=True)
        if len(x) != N or x["d"].duplicated().any() or x["t_plus"].duplicated().any():
            raise SystemExit("AMD: окно M — не %d пар без дублей" % N)
        gap = CAL.pit_table(x, CAL.load_calendar(), CAL.canonical_saturdays())["gap_pit"].to_numpy(int)
        w5 = pd.read_parquet(ROOT / W5, columns=["d", "gap", "beta", "refit_date"])
        _c["win"] = (x, gap, w5)
    return _c["win"]


def _feat(kind: str) -> pd.DataFrame:
    if ("f", kind) not in _c:
        _c[("f", kind)] = pd.read_parquet(ROOT / ("data/regen/harj_struct/AM/feat_%s.parquet" % kind.lower()), columns=FCOLS)
    return _c[("f", kind)]


def ctx(kind: str, y):
    if kind not in KINDS:
        raise SystemExit("amd_world: неизвестный ряд %r" % (kind,))
    x0, gap, w5 = window()
    y = np.asarray(y, float)
    if len(y) != N or not (np.isfinite(y).all() and (y > 0).all()):
        raise SystemExit("amd_world: Y — не %d конечных положительных значений" % N)
    x = x0.copy()
    x["rv"] = y                                      # до build_data и слоёв: реальная RV не нужна
    D = CM.build_data(x, _feat(kind))
    D.labc, D.labp = np.full(N, np.nan), np.full(N, np.nan)
    return RW.Ctx("CK", D, RL.level_arrays("CK", x=x, w5=w5), x, gap)


def world() -> dict:
    if "w" not in _c:
        cs = {k: ctx(k, np.ones(N)) for k in KINDS}
        c = cs["AM"]
        act, npool = np.zeros(N, bool), {}
        for a, b in RW.month_bounds(c):
            npool[a] = len(RL.pool_of("CK", c.D, c.x, a))
            act[a:b] = npool[a] >= RW.MIN_POOL
        _c["w"] = dict(cs=cs, lnf0=c.lnf0.copy(), pi=c.lv.pi.copy(), act=act, n_pool=npool, d=c.x["d"].copy())
    return _c["w"]


def lnM(kind: str, th) -> np.ndarray:
    c = world()["cs"][kind]
    return np.log(CM.forward(torch.as_tensor(np.asarray(th, float)), c.view(np.arange(N)), "CK")["M"].numpy())


def y_of(scen: str, r: int) -> np.ndarray:
    w, z = world(), AS.noise_of(r)
    if scen == "null":
        return np.exp(w["lnf0"]) * z
    if scen != "mem":
        raise SystemExit("amd_world: сценарий %r — только mem или null" % (scen,))
    return np.exp(w["lnf0"] + w["pi"] * lnM("AM", AS.theta_mem(K_MEM))) * z


def g_s0() -> float:
    w, th = world(), AS.theta_mem(K_MEM)
    r = np.exp(w["pi"] * (lnM("AM", th) - lnM("AMT", th)))[w["act"]]
    return float(np.mean(r - np.log(r) - 1.0))


def check_guard() -> list:
    bad = []
    world()
    RL.level_arrays("CK", x=window()[0])                     # w5g без columns — сторож отрезает rv
    if G.leaked() or not G.READ_LOG:
        bad.append("READ_LOG: пуст или есть rv: %s" % G.leaked())
    try:
        pd.read_parquet(ROOT / W5, columns=["d", "rv"])
        bad.append("явный запрос rv не отклонён")
    except SystemExit:
        pass
    return bad


def check_world() -> list:
    bad, w = [], world()
    c = w["cs"]["AM"]
    x, _, w5 = window()
    on = (w5["gap"].to_numpy() == 1) & w5["refit_date"].notna().to_numpy()
    lnf0 = (1.0 - x["pi"].to_numpy(float)) * np.log(x["M"].to_numpy(float)) + x["pi"].to_numpy(float) * np.log(x["C"].to_numpy(float)) + np.where(on, w5["beta"].to_numpy(float), 0.0)
    csv = pd.read_csv(SYN_CSV, dtype=str).set_index("key")["value"]
    y = y_of("mem", 0)
    for k in KINDS:
        ck = ctx(k, y)
        if not (ck.lnf0 == lnf0).all() or not (ck.lnf0 == w["lnf0"]).all():
            bad.append("lnf0 %s ≠ мир побитно" % k)
        if not (ck.rv == y).all() or not np.isnan(ck.D.labc).all() or not np.isnan(ck.D.labp).all():
            bad.append("%s: rv не Y или метки не NaN" % k)
    g = g_s0()
    if g != GS0 or g != float(csv["A.g_s.0"]):
        bad.append("g_s0 = %r ≠ %r" % (g, GS0))
    if float(csv["A.k"]) != K_MEM:
        bad.append("A.k = %s ≠ %g" % (csv["A.k"], K_MEM))
    if int(w["act"].sum()) != 1549 or w["n_pool"][max(w["n_pool"])] != 2192:
        bad.append("активных %d (1549), пул последнего месяца %d (2192)" % (w["act"].sum(), w["n_pool"][max(w["n_pool"])]))
    th = np.asarray(AS.theta_mem(K_MEM), float)
    lnm = np.log(CM.forward(torch.as_tensor(th), c.view(np.arange(N)), "CK")["M"].numpy())
    if not (y == np.exp(lnf0 + x["pi"].to_numpy(float) * lnm) * AS.noise_of(0)).all():
        bad.append("Y(mem, 0) ≠ exp(lnF*)·noise_of(0) побитно")
    if not (y_of("null", 0) == np.exp(lnf0) * AS.noise_of(0)).all():
        bad.append("Y(null, 0) ≠ F⁰·noise_of(0)")
    if G.leaked():
        bad.append("READ_LOG содержит rv: %s" % G.leaked())
    return bad


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    cmds = {"--check-guard": check_guard, "--check-world": check_world}
    if len(a) != 1 or a[0] not in cmds:
        print("usage: python3 -W ignore -m models_v2.s18.amd_world " + " | ".join(cmds))
        return 2
    bad = cmds[a[0]]()
    print("%s: %s" % (a[0], "ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
