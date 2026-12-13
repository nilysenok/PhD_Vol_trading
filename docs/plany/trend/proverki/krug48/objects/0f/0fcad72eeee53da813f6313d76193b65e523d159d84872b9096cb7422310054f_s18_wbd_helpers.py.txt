"""W15-BD, тестировщик: общие помощники для `tests/test_s18_wbd_*.py` (тестов в этом файле нет).
- `mutant(tmp_path, mod, pairs)` — копия `models_v2/s18/<mod>.py` с заменами (old, new); отсутствие якоря — RuntimeError (ошибка теста, не «поймано»).
- `frame()` — кадр BD (реальные d, t⁺, W9-U1n, K2, K3, склад K читаются, read-only); реальная RV заменяется NaN сразу (`wbd_walk.syn_frame`); `world(kind, seed)` — синтетика над W9.
- `oracle_month` — независимое решение месяца на чистом numpy (без `wbd_walk`, `wk_model`, `wq_model`, `ws_model`).
Seeds тестов: 85200 нуль; 85201 PIT; 85202 эффект; 85210…85214 малые миры. Допуск 95200…95299 не вызывается; боевые FREEZE/ADMIT/CHECKPOINT/ALL_TRIALS и выходы W15 не создаются и не меняются (сторож `guard`)."""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "models_v2/s18"
BDD = ROOT / "docs/otchety/harj_struct/W15/BD"
CAUGHT = (AssertionError, SystemExit)
_N = [0]
_F: dict = {}
SEED_NULL, SEED_PIT, SEED_EFF = 85200, 85201, 85202


def mutant(tmp_path, mod: str, pairs=(), tag: str = "m"):
    """Копия модуля с заменами; грузится под уникальным именем. `ROOT` копии указывает на настоящий корень."""
    src = (S18 / (mod + ".py")).read_text(encoding="utf-8")
    for old, new in pairs:
        if old not in src:
            raise RuntimeError("якорь мутанта не найден: %r" % old)
        src = src.replace(old, new)
    f = Path(tmp_path) / (mod + "_" + tag + ".py")
    f.write_text(src, encoding="utf-8")
    _N[0] += 1
    sp = importlib.util.spec_from_file_location("mutbd_%s_%s_%d" % (mod, tag, _N[0]), f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    if hasattr(m, "ROOT"):
        m.ROOT = ROOT
    m.__file_copy__ = f
    return m


def guard_snapshot(paths=None) -> dict:
    """Сторож (№ 204 в, г): существование и sha боевых артефактов — FREEZE / ADMIT.* команды BD, реестр и ключи, выходы W15. Сравнивается «до» и «после» тестов модуля
    (законная заморозка / допуск координатора не краснят сторож)."""
    from models_v2.s18 import w1_reg as REG
    ps = paths or [BDD / "FREEZE.json", BDD / "ADMIT.json", BDD / "ADMIT.lock", ROOT / "data/regen/harj_struct/W15", REG.CKPT, REG.TRIALS]
    out = {}
    for p in ps:
        p = Path(p)
        out[str(p)] = "нет" if not p.exists() else (hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else sorted(str(x.relative_to(p)) for x in p.rglob("*")))
    return out


def _guard_gen():
    before = guard_snapshot()
    yield
    assert guard_snapshot() == before, "тесты изменили боевые FREEZE / ADMIT / реестр / выходы W15"


try:
    import pytest as _pt
    guard = _pt.fixture(scope="module", autouse=True)(_guard_gen)
except ImportError:  # pragma: no cover
    guard = None


def expect_refuse(fn, what):
    try:
        fn()
    except SystemExit:
        return
    except Exception as e:  # noqa: BLE001
        raise AssertionError("%s: не отказ, а %r" % (what, e))
    raise AssertionError("%s: не отказано" % what)


def frame() -> dict:
    """Кадр BD с rv = NaN (кэш; не мутировать — копировать `copy_world`)."""
    if "D" not in _F:
        from models_v2.s18 import wbd_walk as WW
        _F["D"] = WW.syn_frame()
    return _F["D"]


def world(kind: str, seed: int) -> dict:
    """Синтетика над W9: kind 'null' | 'eff' (`wbd_syn`). Кэшируется."""
    k = (kind, seed)
    if k not in _F:
        from models_v2.s18 import wbd_syn as SY
        from models_v2.s18 import wk_syn as KS
        D = frame()
        _F[k] = KS.with_rv(D, SY.null(D, seed) if kind == "null" else SY.eff(D, seed))
    return _F[k]


def copy_world(D: dict, **over) -> dict:
    C = dict(D, rv=D["rv"].copy(), F0=D["F0"].copy(), c=D["c"].copy(), Z={k: z.copy() for k, z in D["Z"].items()}, mask_bd=D["mask_bd"].copy())
    C.update(over)
    return C


# ---------------------------------------------------------------- независимое решение месяца
def my_flip(d) -> np.ndarray:
    di = pd.DatetimeIndex(d)
    return np.array([-1.0 if (12 * y + m) % 2 == 1 else 1.0 for y, m in zip(di.year, di.month)])


def my_mask(D: dict) -> np.ndarray:
    """Маска BD независимо: маска W9 (`masks["main"]`) ∪ первые 5 строк D_M (нет лагов)."""
    mk = np.asarray(D["masks"]["main"], bool).copy()
    mk[:5] = True
    return mk


def my_states(D: dict, c: np.ndarray) -> np.ndarray:
    n = len(c)
    S = np.full((n, 5), np.nan)
    for i in range(1, n):
        S[i, 0] = c[i - 1]
    for i in range(5, n):
        S[i, 1] = float(np.mean(c[i - 5:i]))
    S[:, 2:] = D["Z"]["main"]
    return S


def _std(ZT, ZR):
    mu, sd = ZT.mean(0), ZT.std(0, ddof=1)
    f = lambda Z: np.clip((Z - mu) / sd, -4.0, 4.0)  # noqa: E731
    return np.hstack([np.ones((len(ZT), 1)), f(ZT)]), np.hstack([np.ones((len(ZR), 1)), f(ZR)])


def oracle_month(D: dict, var: str, a: int, b: int, lam1: float = 0.25):
    """-> (lnA на строках R месяца (вне маски; остальные 0), активен ли месяц). Формулы CARD разд. 2: пул t⁺ ≤ D, Ê по строкам < a вне маски, остаток одним Ê, ũ по T, гребень λ = 0,25 на наклоне."""
    d, tp, mk = D["d"], D["tp"], my_mask(D)
    P = np.flatnonzero(tp <= d[a])
    lnA = np.zeros(b - a)
    if len(P) < 630:
        return lnA, False
    c = D["c"] * (my_flip(d) if var == "bdx" else 1.0)
    T = P[~mk[P]]
    R = np.arange(a, b)
    okR = ~mk[R]
    U = D["rv"] / D["F0"]
    if var == "bdl":
        lnA[okR] = float(np.log(np.mean(U[T])))
        return lnA, True
    Q = np.r_[T, R[okR]]
    if var == "bda":
        u = np.abs(c[Q])
    else:
        S, rows = my_states(D, c), np.flatnonzero(~mk[:a])
        XS, XQ = _std(S[rows], S[Q])
        gam = np.linalg.solve(XS.T @ XS / len(rows), XS.T @ c[rows] / len(rows))
        u = c[Q] - XQ @ gam
    XT, XR = _std(u[:len(T), None], u[len(T):, None])
    e = np.log(U[T])
    th = np.linalg.solve(XT.T @ XT / len(T) + np.diag([0.0, 2.0 * lam1]), XT.T @ e / len(T))
    hT, hR = XT @ th, XR @ th
    cmax = float(hT.max())
    m = cmax + float(np.log(np.mean(np.exp(hT - cmax))))
    lnA[okR] = np.clip(hR, hT.min(), hT.max()) - m
    return lnA, True


def oracle_F(D: dict, var: str) -> np.ndarray:
    """F всех 2198 дат: F = W9·e^{ln A} на активных месяцах вне маски, иначе W9 копией."""
    from models_v2.s16 import x1_ya_walk as YA
    pos = YA.month_starts(D["d"])
    F = D["F0"].copy()
    for a, b in zip(pos, pos[1:] + [len(D["d"])]):
        lnA, act = oracle_month(D, var, a, b)
        if act:
            ok = ~my_mask(D)[a:b]
            F[a:b] = np.where(ok, D["F0"][a:b] * np.exp(lnA), D["F0"][a:b])
    return F
