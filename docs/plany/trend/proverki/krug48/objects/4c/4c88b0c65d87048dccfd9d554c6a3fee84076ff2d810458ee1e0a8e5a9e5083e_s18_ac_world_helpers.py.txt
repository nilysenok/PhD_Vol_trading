"""AC-CORE-T, тестировщик: общее для `tests/test_s18_ac_world*.py` (S_AC_SPEC разд. 3–5, 9; GATES_AC W.G1–W.G3).
- `real()` — боевой `models_v2.s18.ac_world` (первым torch, № 152);
- `mutant(edits, tmp)` — копия `ac_world.py` в tmp с точечными заменами `(старое, новое, число вхождений)`; число вхождений проверяется (замена мимо места — ошибка теста, не «пойманный» мутант);
  `sys.modules`, атрибут пакета и сторож `pandas.read_parquet` возвращаются при выходе (класс № 43/52/110/185);
- независимый оракул: `c_star`, `layers`, `sequential` (прямая генерация «день за днём» на префиксе), `ell`.
Ничего не пишется в data/, docs/, реестр, CHECKPOINT. Проверочный набор [20261114, 271, 2, r] не вызывается (только проверка отказа)."""
import contextlib
import importlib
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PKG = "models_v2.s18"
N = 2198
SEED_TUNE = (20261114, 271, 1)
SEED_VALID = (20261114, 271, 2)
ORIG_READ = pd.read_parquet
THETA = {"mem": (0.9, 0.9, 0.0, 0.0, 0.0, 0.0), "int": (0.5, 0.5, 0.0, 0.0, 1.0, 1.0), "null": None, "rob": (0.5, 0.5, 0.0, 0.0, 1.0, 1.0), "weak": (0.3, 0.3, 0.0, 0.0, 0.0, 0.0)}
NOISE = {"mem": "cal", "int": "cal", "null": "cal", "rob": "stress", "weak": "cal"}
SLOW = os.environ.get("AC_SLOW") == "1"


def real():
    import torch  # noqa: F401  (первым, класс № 152)
    return importlib.import_module(PKG + ".ac_world")


def real_source() -> str:
    return (ROOT / "models_v2/s18/ac_world.py").read_text(encoding="utf-8")


def edited(src: str, edits) -> str:
    for old, new, cnt in edits:
        if src.count(old) != cnt:
            raise AssertionError("мутант: %r найдено %d раз, ожидалось %d" % (old, src.count(old), cnt))
        src = src.replace(old, new)
    return src


def restore() -> None:
    g = sys.modules.get(PKG + ".amd_guard")
    if g is not None:
        g.uninstall()
    pd.read_parquet = ORIG_READ


@contextlib.contextmanager
def mutant(edits, tmp):
    import torch  # noqa: F401
    pkg = importlib.import_module(PKG)
    name = PKG + ".ac_world"
    old_m, old_a = sys.modules.get(name), getattr(pkg, "ac_world", None)
    try:
        p = Path(tmp) / "ac_world.py"
        p.write_text(edited(real_source(), edits), encoding="utf-8")
        os.environ["AC_MUT_DIR"] = str(tmp)
        sys.modules.pop(name, None)
        spec = importlib.util.spec_from_file_location(name, p)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        pkg.ac_world = m
        spec.loader.exec_module(m)
        yield m
    finally:
        os.environ.pop("AC_MUT_DIR", None)
        sys.modules.pop(name, None)
        if old_m is not None:
            sys.modules[name] = old_m
        if old_a is not None:
            pkg.ac_world = old_a
        restore()


# ---- независимый оракул (формулы разд. 3.1, 3.2; код слоёв — тот же `cm_layers.layers`, как требует спецификация) ----
def window():
    from models_v2.s18 import amd_world as AW
    return AW.window()


def layers(y, c, x=None, gap=None):
    from models_v2.s18 import cm_layers as CL
    x0, g0, _ = window()
    x = (x0 if x is None else x).copy()
    x["rv"] = np.asarray(y, float)
    return CL.layers(x, np.asarray(c, float), g0 if gap is None else gap)


def c_star(scen: str):
    """C* = cfg8·exp(ln 𝓜_AM(θ*)) — независимо от ac_world (через `al_world.lnM`); null — cfg8."""
    from models_v2.s18 import al_world as AWL
    c8 = window()[0]["C"].to_numpy(float)
    th = THETA[scen]
    return c8.copy() if th is None else c8 * np.exp(AWL.lnM("AM", th))


def z_tune(r: int, kind: str = "cal"):
    from models_v2.s18 import iv_syn as IS
    return IS.noise(np.random.default_rng(np.random.SeedSequence([*SEED_TUNE, r])), N, kind)


def sequential(c, z, n: int):
    """Прямая генерация «день за днём» (разд. 3.1): F*_d — слои над парами, закрытыми к d (Y_d — заглушка 1, в состояние дня d не входит), затем Y_d = F*_d·Z_d.
    Префикс окна из k + 1 строк: для дня k слои видят только строки ≤ k. Возвращает F*[:n], Y[:n]."""
    x0, gap, _ = window()
    k0 = int(np.flatnonzero(x0["d"].to_numpy() >= np.datetime64("2018-07-02"))[0]) + 1      # короче префикс — слои отказывают (нет первого торгового дня месяца)
    junk = np.exp(np.random.default_rng(7).normal(size=N))                                  # будущее — мусор: если слои его читают, F*_d изменится
    y = np.ones(n)
    f = np.zeros(n)
    for k in range(n):
        if k >= k0:
            f[k] = layers(np.r_[y[:k], 1.0], c[:k + 1], x0.iloc[:k + 1], gap[:k + 1])["F"].to_numpy()[k]
        else:
            f[k] = layers(np.r_[y[:k], junk[k:]], c)["F"].to_numpy()[k]
        y[k] = f[k] * z[k]
    return f, y


def f_day(layers_fn, c, y_past, d: int, stub: float, own=None) -> float:
    """F_d по определению Ж-272 (S_AC_SPEC_ADD разд. 5): Y⁽ᵈ⁾ — позиции j < d известны, позиции j ≥ d — заглушка `stub`; `own` — значение, вписанное в позицию d до вызова (мутация «в F_d использован Y_d»)."""
    y = np.asarray(y_past, float).copy()
    y[d:] = stub
    if own is not None:
        y[d] = own
    return float(layers_fn(y, c)["F"].to_numpy()[d])


def ell(fs, f):
    r = np.asarray(fs, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0
