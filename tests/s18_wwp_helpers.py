"""W15-WP, тестировщик: общие помощники для `tests/test_s18_wwp_*.py` (тестов в этом файле нет).
- `mutant(tmp_path, mod, pairs, tag)` — копия `models_v2/s18/<mod>.py` с заменами (old, new); нет якоря — RuntimeError (ошибка теста, не «поймано»).
- `world(PW)` — кадр прохода на СИНТЕТИЧЕСКОМ складе (seed 86000; реальные d, t⁺, W9-U1n, S-RCK только читаются, реальная RV сразу заменена: `KS.with_rv`).
- `opt_cert(...)` — независимая проверка оптимума цели WP (своя запись J, двойственные веса NNLS, обход по направлениям, опорное значение SLSQP) — не код `wwp_model`.
- `guard` — сторож боевых артефактов (№ 204 в, г): состояние FREEZE / ADMIT.* WP, реестр и ключи, выходы W15 до == после тестов модуля.
Seeds тестов: 86000 склад; 86001 PIT; 86002 выброс; 86010…86019 миры; 86020… решатель; 86090… малые. Допуск 96000…96099 не вызывается; боевые FREEZE / ADMIT / CHECKPOINT не создаются."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize, nnls  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "models_v2/s18"
CAUGHT = (AssertionError, SystemExit, ArithmeticError, np.linalg.LinAlgError, ValueError)
_N = [0]
_W: dict = {}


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
    sp = importlib.util.spec_from_file_location("mutwp_%s_%s_%d" % (mod, tag, _N[0]), f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    if hasattr(m, "ROOT"):
        m.ROOT = ROOT
    m.__file_copy__ = f
    return m


@contextlib.contextmanager
def patched_ctx(obj, **kw):
    """Временная подмена атрибутов модуля (в том числе копии-мутанта); восстанавливается всегда."""
    old = {k: getattr(obj, k) for k in kw}
    for k, v in kw.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


def is_caught(check, *a, **k) -> bool:
    """True — проверка `check` отказала (AssertionError / SystemExit / арифметика) на переданном (мутантном) объекте; False — прошла молча."""
    try:
        check(*a, **k)
    except CAUGHT:
        return True
    return False


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ("нет" if not p.exists() else str(sorted(x.name for x in p.rglob("*"))))


def guard_snapshot(paths=None) -> dict:
    """Состояние боевых артефактов (существование и sha): FREEZE / ADMIT.* команды WP, реестр и ключи, каталог выходов W15 (список имён). Сравнивается «до» и «после», а не требует отсутствия:
    законная заморозка / допуск координатора не краснят сторож (№ 204 г)."""
    from models_v2.s18 import w1_reg as REG
    d = ROOT / "docs/otchety/harj_struct/W15/WP"
    ps = paths or [d / "FREEZE.json", d / "ADMIT.json", d / "ADMIT.lock", ROOT / "data/regen/harj_struct/W15", REG.CKPT, REG.TRIALS]
    return {str(Path(p)): _sha(Path(p)) for p in ps}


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


# ---------------------------------------------------------------- мир для прохода
def syn_store(seed: int = 86000, nan_u_rows=()) -> dict:
    """Синтетический «склад» wdr-1: даты = d из rck; u, dr, er — случайные положительные; первые 40 дней и каждый 211-й — NaN во всех трёх (маска); `nan_u_rows` — NaN только в u."""
    from models_v2.s18 import wf_data as WFD
    x = pd.read_parquet(WFD.RCK, columns=["d"])
    rng = np.random.default_rng(seed)
    n = len(x)
    er = np.exp(rng.normal(0.0, 0.4, n))
    dr = er * np.exp(rng.normal(0.0, 0.6, n))
    u = dr - er
    bad = np.zeros(n, bool)
    bad[:40] = True
    bad[np.arange(100, n, 211)] = True
    for k in (u, dr, er):
        k[bad] = np.nan
    if len(nan_u_rows):
        u[np.asarray(nan_u_rows, int)] = np.nan
    return dict(dates=pd.DatetimeIndex(x["d"]), u=u, dr=dr, er=er, K=np.full(n, 52), rv=np.ones(n), D=dr, E=er, se=np.zeros(n))


def world(PW, nan_u_rows=(), seed: int = 86000) -> dict:
    """Кадр прохода на синтетическом складе; реальная RV заменена NaN. Кэш по (seed, nan_u_rows); кадр не мутируется (мутирующие тесты берут `copy_world`)."""
    from models_v2.s18 import wk_syn as KS
    key = (PW.__name__, seed, tuple(nan_u_rows))
    if key not in _W:
        _W[key] = PW.frame(syn_store(seed, nan_u_rows), check=False)
    D = _W[key]
    return KS.with_rv(D, np.full(len(D["F0"]), np.nan))


def copy_world(D: dict, **over) -> dict:
    C = dict(D, rv=D["rv"].copy(), F0=D["F0"].copy(), FR=D["FR"].copy(), Z={k: z.copy() for k, z in D["Z"].items()})
    C.update(over)
    return C


# ---------------------------------------------------------------- независимая проверка оптимума цели WP
LAM = 0.25


def jobj(th, X, U, lab, gamma: float) -> tuple:
    """Своя запись: блоки — списком срезов по меткам, d = U e^{−h} + h − U; -> (J, G_b, ∇G_b)."""
    Gs, gs = [], []
    for k in range(int(lab.max()) + 1):
        i = np.flatnonzero(lab == k)
        h = X[i] @ th
        q = U[i] * np.exp(-h)
        Gs.append(float(np.mean(q + h - U[i])))
        gs.append(np.array([float(np.mean(X[i, j] * (1.0 - q))) for j in range(X.shape[1])]))
    h = X @ th
    q = U * np.exp(-h)
    F0 = float(np.mean(q + h - U))
    g0 = np.array([float(np.mean(X[:, j] * (1.0 - q))) for j in range(X.shape[1])])
    return (1.0 - gamma) * F0 + gamma * max(Gs) + LAM * th[1] ** 2, np.array(Gs), np.array(gs), g0


def my_labels(n: int, size: int = 126) -> np.ndarray:
    """Своя разметка: блоки по 126 от КОНЦА, остаток (< 126) — к самому старому блоку."""
    k = n // size
    return np.maximum(k - 1 - (n - 1 - np.arange(n)) // size, 0)


def opt_cert(th, X, U, lab, gamma: float) -> dict:
    """Сертификат оптимума выпуклой J: невязка стационарности по NNLS-весам почти активных блоков (Σ y = γ строкой), min J(θ + δ) − J(θ) по 16 направлениям |δ| = 1e-5,
    J(θ) − J(SLSQP-эпиграф) (опорное значение: эпиграф min t, G_b ≤ t)."""
    th = np.asarray(th, float)
    J0, G, g, g0 = jobj(th, X, U, lab, gamma)
    A = np.flatnonzero(G >= G.max() - 1e-8)
    tgt = -((1.0 - gamma) * g0 + 2.0 * np.r_[0.0, LAM * th[1]])
    y, _ = nnls(np.vstack([g[A].T, np.ones(len(A))]), np.r_[tgt, gamma])
    st = max(float(np.max(np.abs(g[A].T @ y - tgt))), abs(float(y.sum()) - gamma))
    dirs = [np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    inc = min(jobj(th + 1e-5 * v, X, U, lab, gamma)[0] for v in dirs) - J0
    K = int(lab.max()) + 1
    cons = [dict(type="ineq", fun=lambda z, k=k: z[2] - jobj(z[:2], X, U, lab, gamma)[1][k]) for k in range(K)]
    mean_d = lambda t: float(np.mean(U * np.exp(-(X @ t)) + X @ t - U))  # noqa: E731
    ref = minimize(lambda z: (1.0 - gamma) * mean_d(z[:2]) + gamma * z[2] + LAM * z[1] ** 2, np.r_[th, G.max() + 1e-3], constraints=cons, method="SLSQP",
                   options=dict(ftol=1e-15, maxiter=500))
    return dict(stat=st, inc=inc, J=J0, J_ref=float(ref.fun) if ref.success else np.nan, G=G, y=y)


def world_xu(n: int = 1300, beta: float = 0.15, seed: int = 86020, sign=lambda i: 1.0, sd: float = 0.5):
    """Синтетический пул (X, U): x̃ — стандартизованный с обрезкой ±4, U = exp(β·s_i·x̃ − 0,125 + sd·ξ); знак эффекта `sign(i)` по строке."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    X = np.column_stack([np.ones(n), np.clip((z - z.mean()) / z.std(ddof=1), -4, 4)])
    g = np.array([beta * sign(i) for i in range(n)]) * X[:, 1]
    return X, np.exp(g - 0.125 + sd * rng.standard_normal(n))
