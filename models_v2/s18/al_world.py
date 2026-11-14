"""S-AL (Ж-270; `S_AL_SPEC.md`, разд. 4–5, 8), лист AL-CORE: мир синтетики без чтения реальной RV t⁺, ряды AM, AMT, AMP.
Статус: DEVELOPMENT. Окно M и сторож — `amd_world.window`, `amd_guard` (первой строкой, до чтения parquet); `am_walk.ctx`, `x1_w3_core.load`, `cm_layers.inputs` не используются.
Публичное API:
- `KINDS = ("AM", "AMT", "AMP")`; `SCEN` — сценарий → θ* (mem, int, weak; null — без θ*); `GS` — g_s сценариев (разд. 5.2); `SEEDS` — набор → сид (tune, valid);
- `window() -> (x, gap, w5)` = `amd_world.window()`; `ctx(kind, y) -> Ctx`: rv := Y до `build_data` и слоёв, метки c_{t⁺}, p_{t⁺} = NaN, признаки `AM/feat_<kind>.parquet`;
- `world() -> dict` (cs, lnf0, pi, act, n_pool, d): Y-независимые входы; `lnM(kind, th)`; `lnF_star(scen)` = ln F⁰ + π·ln 𝓜(θ*; признаки AM) (null → ln F⁰);
- `z_of(set, r)` — шум `iv_syn.noise(default_rng(SeedSequence([20261114, 270, 1|2, r])), 2198, "cal")`; `y_of(scen, set, r)` = F*·Z; `g_s(scen)` — разрыв «AM против AMT» аналитически, без Y.
Запуск: `python3 -W ignore -m models_v2.s18.al_world --check-guard` (только чтение)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
from models_v2.s18 import amd_guard as G

G.install()     # первой строкой входа, до любого чтения parquet

import sys

import numpy as np
import pandas as pd

from models_v2.s18 import amd_world as AW
from models_v2.s18 import cm_model as CM
from models_v2.s18 import iv_syn as IS
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW

torch.set_num_threads(1)
ROOT, N = AW.ROOT, AW.N
KINDS = ("AM", "AMT", "AMP")
SCEN = {"mem": (1.0, 1.0, 0.0, 0.0, 0.0, 0.0), "int": (0.5, 0.5, 0.0, 0.0, 1.0, 1.0), "weak": (0.3, 0.3, 0.0, 0.0, 0.0, 0.0), "null": None}
GS = {"mem": 0.0027506422160194213, "int": 0.009391501795834312, "weak": 0.0002425164274928741}
SEEDS = {"tune": (20261114, 270, 1), "valid": (20261114, 270, 2)}
_c: dict = {}


def window() -> tuple:
    return AW.window()


def _feat(kind: str) -> pd.DataFrame:
    if kind not in KINDS:
        raise SystemExit("al_world: неизвестный ряд %r" % (kind,))
    if kind not in _c:
        _c[kind] = pd.read_parquet(ROOT / ("data/regen/harj_struct/AM/feat_%s.parquet" % kind.lower()), columns=AW.FCOLS)
    return _c[kind]


def ctx(kind: str, y):
    f = _feat(kind)
    x0, gap, w5 = window()
    y = np.asarray(y, float)
    if len(y) != N or not (np.isfinite(y).all() and (y > 0).all()):
        raise SystemExit("al_world: Y — не %d конечных положительных значений" % N)
    x = x0.copy()
    x["rv"] = y                                      # до build_data и слоёв: реальная RV не нужна
    D = CM.build_data(x, f)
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


def lnF_star(scen: str) -> np.ndarray:
    if scen not in SCEN:
        raise SystemExit("al_world: сценарий %r не из %s" % (scen, list(SCEN)))
    w = world()
    return w["lnf0"].copy() if SCEN[scen] is None else w["lnf0"] + w["pi"] * lnM("AM", SCEN[scen])


def z_of(name: str, r: int) -> np.ndarray:
    if name not in SEEDS:
        raise SystemExit("al_world: набор %r не из %s" % (name, list(SEEDS)))
    return IS.noise(np.random.default_rng(np.random.SeedSequence([*SEEDS[name], r])), N, "cal")


def y_of(scen: str, name: str, r: int) -> np.ndarray:
    return np.exp(lnF_star(scen)) * z_of(name, r)


def g_s(scen: str) -> float:
    if scen not in SCEN:
        raise SystemExit("al_world: сценарий %r не из %s" % (scen, list(SCEN)))
    if SCEN[scen] is None:
        return 0.0
    w = world()
    r = np.exp(w["pi"] * (lnM("AM", SCEN[scen]) - lnM("AMT", SCEN[scen])))[w["act"]]
    return float(np.mean(r - np.log(r) - 1.0))


def main(argv=None) -> int:
    a = list(sys.argv[1:] if argv is None else argv)
    if a != ["--check-guard"]:
        print("usage: python3 -W ignore -m models_v2.s18.al_world --check-guard")
        return 2
    bad = AW.check_guard()
    print("--check-guard: %s" % ("ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
