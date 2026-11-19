"""W15-LB, тестировщик: общие помощники для `tests/test_s18_wlb_*.py` (тестов в этом файле нет).
- `mutant(tmp_path, mod, pairs)` — копия `models_v2/s18/<mod>.py` с заменами (old, new); нет якоря — RuntimeError (ошибка теста, не «поймано»).
- `frame()` — кадр LB (реальные d, t⁺, W9-U1n, склад K читаются, read-only); реальная RV сразу NaN (`wlb_walk.syn_frame`); `world(kind, seed)` — синтетика над W9.
- `oracle_F` — независимое решение месяца на чистом numpy/scipy-free Ньютоне (без `wlb_walk`, `wk_model`, `wq_model`, `ws_model`).
Seeds тестов: 85600 нуль; 85601 PIT; 85602 эффект; 85610… малые миры. Допуск 95600…95699 не вызывается; боевые FREEZE/ADMIT/CHECKPOINT/ALL_TRIALS и выходы W15 не создаются (сторож `guard`;
пути по умолчанию, связанные при определении функций, тесты не используют — путь всегда явный или подменён, № 204 в, г)."""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "models_v2/s18"
LBD = ROOT / "docs/otchety/harj_struct/W15/LB"
CAUGHT = (AssertionError, SystemExit)
_N = [0]
_F: dict = {}
SEED_NULL, SEED_PIT, SEED_EFF = 85600, 85601, 85602


def mutant(tmp_path, mod: str, pairs=(), tag: str = "m"):
    """Копия модуля с заменами; грузится под уникальным именем; `ROOT` копии указывает на настоящий корень."""
    src = (S18 / (mod + ".py")).read_text(encoding="utf-8")
    for old, new in pairs:
        if old not in src:
            raise RuntimeError("якорь мутанта не найден: %r" % old)
        src = src.replace(old, new)
    f = Path(tmp_path) / (mod + "_" + tag + ".py")
    f.write_text(src, encoding="utf-8")
    _N[0] += 1
    sp = importlib.util.spec_from_file_location("mutlb_%s_%s_%d" % (mod, tag, _N[0]), f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    if hasattr(m, "ROOT"):
        m.ROOT = ROOT
    return m


def guard_snapshot(paths=None) -> dict:
    """Сторож (№ 204 в, г): наличие и sha боевых артефактов LB (FREEZE, ADMIT.*), реестр и ключи, выходы W15. «До» и «после» тестов модуля сравниваются."""
    from models_v2.s18 import w1_reg as REG
    ps = paths or [LBD / "FREEZE.json", LBD / "ADMIT.json", LBD / "ADMIT.lock", ROOT / "data/regen/harj_struct/W15", REG.CKPT, REG.TRIALS]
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
    """Кадр LB с rv = NaN (кэш; не мутировать — `copy_world`)."""
    if "D" not in _F:
        from models_v2.s18 import wlb_walk as WW
        _F["D"] = WW.syn_frame()
    return _F["D"]


def world(kind: str, seed: int) -> dict:
    """Синтетика над W9: 'null' | 'eff' (`wlb_syn`). Кэшируется."""
    k = (kind, seed)
    if k not in _F:
        from models_v2.s18 import wk_syn as KS
        from models_v2.s18 import wlb_syn as SY
        D = frame()
        _F[k] = KS.with_rv(D, SY.null(D, seed) if kind == "null" else SY.eff(D, seed))
    return _F[k]


def copy_world(D: dict, **over) -> dict:
    C = dict(D, rv=D["rv"].copy(), F0=D["F0"].copy(), Z={k: z.copy() for k, z in D["Z"].items()}, mask_lb=D["mask_lb"].copy())
    C.update(over)
    return C


# ---------------------------------------------------------------- независимое решение месяца
def _std(ZT, ZR):
    mu, sd = ZT.mean(0), ZT.std(0, ddof=1)
    f = lambda Z: np.clip((Z - mu) / sd, -4.0, 4.0)  # noqa: E731
    return np.hstack([np.ones((len(ZT), 1)), f(ZT)]), np.hstack([np.ones((len(ZR), 1)), f(ZR)])


def _ridge(X, e, lam1=0.25):
    return np.linalg.solve(X.T @ X / len(e) + np.diag([0.0, 2.0 * lam1]), X.T @ e / len(e))


def _point(X, U, lam1=0.25):
    """Минимум mean(U e^{−Xθ} + Xθ) + λ·θ₁² — свой Ньютон (независимо от wq_model)."""
    n, L = len(U), np.diag([0.0, lam1])
    th = np.array([np.log(U.mean()), 0.0])
    for _ in range(100):
        q = U * np.exp(-(X @ th))
        gr = X.T @ (1.0 - q) / n + 2.0 * L @ th
        if np.max(np.abs(gr)) < 1e-13:
            break
        st = np.linalg.solve((X * q[:, None]).T @ X / n + 2.0 * L, gr)
        th = th - st
    return th


def my_lme(h):
    c = h.max()
    return c + np.log(np.mean(np.exp(h - c)))


def oracle_month(D: dict, var: str, a: int, b: int):
    """-> (lnA строк месяца [a, b): вне маски; прочие 0, активен ли). CARD разд. 2: пул t⁺ ≤ D, блоки K = ⌊(|T|−252)/126⌋, остатки центра вне блока, J по Ω."""
    d, tp, mk = D["d"], D["tp"], np.asarray(D["masks"]["main"], bool)
    z = D["Z"]["main"][:, [1]]
    P = np.flatnonzero(tp <= d[a])
    lnA = np.zeros(b - a)
    if len(P) < 630:
        return lnA, False
    assert (np.diff(tp[P]) >= 0).all(), "t⁺ не монотонен по индексу (оракул предполагает порядок t⁺)"
    T = P[~mk[P]]
    R = np.arange(a, b)
    okR = ~mk[R]
    Rr = R[okR]
    U = D["rv"] / D["F0"]
    e = np.log(U)
    XT, XR = _std(z[T], z[Rr])
    if var == "lbd":
        lnA[okR] = XR @ _point(XT, U[T])
        return lnA, True
    ca = XR @ _ridge(XT, e[T])
    n = len(T)
    K = (n - 252) // 126
    rs, om = [], []
    for k in range(K):
        v0 = n - 126 * (K - k)
        Tk, Vk = T[:v0], T[v0:v0 + 126]
        XTk, XV = _std(z[Tk], z[Vk])
        rs.append(e[Vk] - XV @ _ridge(XTk, e[Tk]))
        om.append(Vk)
    r, Om = np.concatenate(rs), np.concatenate(om)
    XO, XRJ = _std(z[Om], z[Rr])
    if var == "lb1":
        cj = XRJ @ _point(XO, np.exp(r))
    elif var == "lb0":
        cj = my_lme(r)
    elif var == "lbn":
        cj = 0.5 * np.exp(XRJ @ _point(XO, r * r))
    else:
        cj = 0.0
    lnA[okR] = ca + cj
    return lnA, True


def oracle_F(D: dict, var: str) -> np.ndarray:
    from models_v2.s16 import x1_ya_walk as YA
    pos = YA.month_starts(D["d"])
    mk = np.asarray(D["masks"]["main"], bool)
    F = D["F0"].copy()
    for a, b in zip(pos, pos[1:] + [len(D["d"])]):
        lnA, act = oracle_month(D, var, a, b)
        if act:
            F[a:b] = np.where(~mk[a:b], D["F0"][a:b] * np.exp(lnA), D["F0"][a:b])
    return F
