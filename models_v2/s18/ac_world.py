"""S-AC (Ж-271; `S_AC_SPEC.md`, разд. 3–5, 9), лист AC-CORE: согласованный генератор истины, уровни А и Б, ctx ряда. Без чтения реальной RV t⁺.
Статус: DEVELOPMENT. Слои — `cm_layers.layers` (те же, что у рабочего прогноза), без копий; мир — `al_world` (сторож `amd_guard` первой строкой).
Публичное API:
- `SCEN` — сценарий → (θ*, шум); `SEEDS` — набор → сид (tune [20261114, 271, 1], valid [20261114, 271, 2]); `CALLS` — журнал вызовов шума (набор, r, шум);
- `z_of(set, r, kind)`: valid отказывает без флага `set_valid_flag(True)` (ставит только `ac_syn.run` после сверки FREEZE); `c_star(scen)` = cfg8·𝓜_AM(θ*);
- `layers_of(y, c)`: слои над окном M с rv := y; `generate(c, z, kmax=400)`: Пикар F ← 𝓛(F·Z, C).F до побитной неподвижной точки → dict(F, Y, z, pi, beta, refit, iters);
- `level0(Y)` — L⁰ (уровень Б: слои над cfg8 по Y); `level_frozen(gen)` — π*, β*·1[gap = 1 ∧ refit*] (уровень А); `ctx(kind, level, gen)` — `al_world.ctx(kind, Y)` с заменой только уровня;
- `f_a(gen, C)` — выпуск уровня А; `e_of(fstar, f)` — e(F) = mean_{активные} ℓ(F*, F); `world_rep(scen, set, r)` — генерация (кэш настроечного набора `AC/tune/<scen>_r<r>.npz`).
Запуск: `python3 -W ignore -m models_v2.s18.ac_world --check-fixed --check-pit | --check-nest | --check-path` (только чтение)."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
from models_v2.s18 import amd_guard as G

G.install()     # первой строкой входа, до любого чтения parquet

import hashlib
import sys
from pathlib import Path

import numpy as np

from models_v2.s18 import al_world as AL
from models_v2.s18 import cm_layers as CL
from models_v2.s18 import iv_syn as IS
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk_ctx as RC

torch.set_num_threads(1)
ROOT, N = AL.ROOT, AL.N
KMAX = 400
SCEN = {"mem": ((0.9, 0.9, 0.0, 0.0, 0.0, 0.0), "cal"), "int": ((0.5, 0.5, 0.0, 0.0, 1.0, 1.0), "cal"),
        "null": (None, "cal"), "rob": ((0.5, 0.5, 0.0, 0.0, 1.0, 1.0), "stress"), "weak": ((0.3, 0.3, 0.0, 0.0, 0.0, 0.0), "cal")}
SEEDS = {"tune": (20261114, 271, 1), "valid": (20261114, 271, 2)}
CALLS: list = []
TUNE_DIR = ROOT / "data/regen/harj_struct/AC/tune"
_flag = {"valid": False}


def set_valid_flag(on: bool) -> None:
    """Только `ac_syn.run` после сверки FREEZE (разд. 7); проверки AC-SYN и AC-V — на чтение после записи `S.AC.SYN`."""
    _flag["valid"] = bool(on)


def _scen(scen: str) -> tuple:
    if scen not in SCEN:
        raise SystemExit("ac_world: сценарий %r не из %s" % (scen, list(SCEN)))
    return SCEN[scen]


def z_of(name: str, r: int, kind: str = "cal") -> np.ndarray:
    if name not in SEEDS:
        raise SystemExit("ac_world: набор %r не из %s" % (name, list(SEEDS)))
    if name == "valid" and not _flag["valid"]:
        raise SystemExit("ac_world: проверочный набор — только из ac_syn.run после сверки FREEZE")
    CALLS.append((name, int(r), kind))
    return IS.noise(np.random.default_rng(np.random.SeedSequence([*SEEDS[name], int(r)])), N, kind)


def c_star(scen: str) -> np.ndarray:
    th = _scen(scen)[0]
    c8 = AL.window()[0]["C"].to_numpy(float)
    return c8.copy() if th is None else c8 * np.exp(AL.lnM("AM", th))


def layers_of(y, c) -> "pd.DataFrame":  # noqa: F821
    x0, gap, _ = AL.window()
    x = x0.copy()
    x["rv"] = np.asarray(y, float)
    return CL.layers(x, np.asarray(c, float), gap)


def generate(c, z, kmax: int = KMAX) -> dict:
    """Пикар до побитной остановки (F⁽ᵏ⁺¹⁾ == F⁽ᵏ⁾); начало — F⁰ мира. Не сошёлся за kmax — стоп."""
    z = np.asarray(z, float)
    f = np.exp(AL.world()["lnf0"]).copy()
    for k in range(1, kmax + 1):
        L = layers_of(f * z, c)
        fn = L["F"].to_numpy(float)
        if (fn == f).all():
            return dict(F=f, Y=f * z, z=z, pi=L["pi"].to_numpy(float), beta=L["beta_gap"].to_numpy(float), refit=L["refit_date"].to_numpy(), iters=k)
        f = fn
    raise SystemExit("ac_world: итерация Пикара не сошлась за %d шагов" % kmax)


def _lnb() -> np.ndarray:
    return np.log(AL.window()[0]["M"].to_numpy(float))


def _lv(pi, beta, refit) -> "RL.Lv":
    on = (AL.window()[1] == 1) & ~np.isnat(np.asarray(refit))
    return RL.Lv(pi, _lnb(), np.where(on, beta, 0.0), np.ones(N))


def level0(y) -> "RL.Lv":
    """L⁰ (уровень Б): слои над cfg8 по тем же Y."""
    L = layers_of(y, AL.window()[0]["C"].to_numpy(float))
    return _lv(L["pi"].to_numpy(float), L["beta_gap"].to_numpy(float), L["refit_date"].to_numpy())


def level_frozen(gen: dict) -> "RL.Lv":
    return _lv(gen["pi"], gen["beta"], gen["refit"])


def ctx(kind: str, level: str, gen: dict):
    if level not in ("A", "B"):
        raise SystemExit("ac_world: уровень %r не из A, B" % (level,))
    c = AL.ctx(kind, gen["Y"])                       # D на Y, метки NaN, признаки `AM/feat_<kind>.parquet`
    return RC.Ctx("CK", c.D, level0(gen["Y"]) if level == "B" else level_frozen(gen), c.x, c.gap)


def f_a(gen: dict, c) -> np.ndarray:
    lv = level_frozen(gen)
    return np.exp((1.0 - lv.pi) * lv.lnb + lv.pi * np.log(np.asarray(c, float)) + lv.bg)


def e_of(fstar, f) -> float:
    r = np.asarray(fstar, float) / np.asarray(f, float)     # разд. 3.2: r − ln r − 1; при F ≡ F* ровно 0 (в `r_loss.ell` — с погрешностью 1e-17)
    return float(np.mean((r - np.log(r) - 1.0)[AL.world()["act"]]))


def _code_sha() -> str:
    h = hashlib.sha256()
    for m in sorted(sys.modules.values(), key=lambda m: getattr(m, "__file__", None) or ""):
        p = getattr(m, "__file__", None)
        if p and str(p).startswith(str(ROOT / "models_v2")) and p.endswith(".py"):
            h.update(Path(p).name.encode() + Path(p).read_bytes())
    return h.hexdigest()[:16]


def world_rep(scen: str, name: str, r: int) -> dict:
    """Генерация повтора; настроечный набор кэшируется (ключ: sha модулей замыкания, сценарий, сид, Д5)."""
    th, kind = _scen(scen)
    if name != "tune":
        return generate(c_star(scen), z_of(name, r, kind))
    key = "%s|%s|%s|%s" % (_code_sha(), scen, SEEDS["tune"], r)
    f = TUNE_DIR / ("%s_r%d.npz" % (scen, r))
    if f.exists():
        d = np.load(f, allow_pickle=False)
        if str(d["key"]) == key:
            return dict(F=d["F"], Y=d["Y"], z=d["z"], pi=d["pi"], beta=d["beta"], refit=d["refit"], iters=int(d["iters"]))
    g = generate(c_star(scen), z_of(name, r, kind))
    TUNE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(f, key=np.array(key), **{k: np.asarray(v) for k, v in g.items()})
    return g


def main(argv=None) -> int:
    from models_v2.s18 import ac_world_chk as K
    return K.main(sys.argv[1:] if argv is None else list(argv))


if __name__ == "__main__":
    raise SystemExit(main())
