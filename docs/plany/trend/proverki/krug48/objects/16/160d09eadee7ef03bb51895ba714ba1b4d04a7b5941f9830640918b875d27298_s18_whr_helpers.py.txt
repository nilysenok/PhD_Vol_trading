"""W15-HR, тестировщик: общие помощники для `tests/test_s18_whr_*.py` (тестов в этом файле нет).
- `mutant(tmp_path, mod, pairs)` — копия `models_v2/s18/<mod>.py` с заменами (old, new); отсутствие якоря — RuntimeError (ошибка теста, не «поймано»).
- `graph_mutant(tmp_path, pairs)` — копия `whr_graph` с общим кэшем архива (`_A`), чтобы не грузить архив заново.
- `frame()` — кадр HR (реальные d, t⁺, W9-U1n, Δ, ln K1/W9; реальная RV заменена NaN сразу, `whr_walk.syn_frame`); `world(kind, seed)` — синтетика над W9.
- `oracle_month` — независимое решение месяца на чистом numpy (без `whr_walk`, `wk_model`, `wq_model`, `ws_model`).
Seeds тестов: 85500 нуль; 85501 PIT; 85502 эффект; 85510…85514 малые миры. Допуск 95500…95599 не вызывается (только читается как константа в проверке seeds);
боевые FREEZE/ADMIT/CHECKPOINT/ALL_TRIALS и выходы W15/HR не создаются и не меняются (сторож `guard`)."""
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
HRD = ROOT / "docs/otchety/harj_struct/W15/HR"
CAUGHT = (AssertionError, SystemExit)
_N = [0]
_F: dict = {}
SEED_NULL, SEED_PIT, SEED_EFF = 85500, 85501, 85502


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
    sp = importlib.util.spec_from_file_location("mutwhr_%s_%s_%d" % (mod, tag, _N[0]), f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    if hasattr(m, "ROOT"):
        m.ROOT = ROOT
    m.__file_copy__ = f
    return m


def graph_mutant(tmp_path, pairs=(), tag: str = "g"):
    """Копия `whr_graph` с заменами; архив (`arch`) общий с настоящим модулем (кэш `_A`)."""
    from models_v2.s18 import whr_graph as GR
    m = mutant(tmp_path, "whr_graph", pairs, tag)
    m._A.update(GR.arch())
    return m


def guard_snapshot(paths=None) -> dict:
    """Сторож (№ 204 в, г): существование и sha боевых артефактов — FREEZE / ADMIT.* команды HR, выходы W15/HR, реестр и ключи. Сравнивается «до» и «после» тестов модуля
    (законная заморозка / допуск координатора не краснят сторож). Каталоги других команд W15 не охраняются (пишут параллельно)."""
    from models_v2.s18 import w1_reg as REG
    ps = paths or [HRD / "FREEZE.json", HRD / "ADMIT.json", HRD / "ADMIT.lock", ROOT / "data/regen/harj_struct/W15/HR", REG.CKPT, REG.TRIALS]
    out = {}
    for p in ps:
        p = Path(p)
        out[str(p)] = "нет" if not p.exists() else (hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else sorted(str(x.relative_to(p)) for x in p.rglob("*")))
    return out


def _guard_gen():
    before = guard_snapshot()
    yield
    assert guard_snapshot() == before, "тесты изменили боевые FREEZE / ADMIT / реестр / выходы W15/HR"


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
    """Кадр HR с rv = NaN (кэш; не мутировать — копировать `copy_world`)."""
    if "D" not in _F:
        from models_v2.s18 import whr_walk as WW
        _F["D"] = WW.syn_frame()
    return _F["D"]


def world(kind: str, seed: int) -> dict:
    """Синтетика над W9: kind 'null' | 'eff' (`whr_syn`). Кэшируется."""
    k = (kind, seed)
    if k not in _F:
        from models_v2.s18 import whr_syn as SY
        from models_v2.s18 import wk_syn as KS
        D = frame()
        _F[k] = KS.with_rv(D, SY.null(D, seed) if kind == "null" else SY.eff(D, seed))
    return _F[k]


def copy_world(D: dict, **over) -> dict:
    C = dict(D, rv=D["rv"].copy(), F0=D["F0"].copy(), delta=D["delta"].copy(), k1=D["k1"].copy(), mask_hr=D["mask_hr"].copy())
    C.update(over)
    return C


# ---------------------------------------------------------------- независимое решение месяца
def _std(ZT, ZR):
    mu, sd = ZT.mean(0), ZT.std(0, ddof=1)
    f = lambda Z: np.clip((Z - mu) / sd, -4.0, 4.0)  # noqa: E731
    return np.hstack([np.ones((len(ZT), 1)), f(ZT)]), np.hstack([np.ones((len(ZR), 1)), f(ZR)])


def oracle_month(D: dict, var: str, a: int, b: int, lam1: float = 0.25):
    """-> (ln A на строках месяца [a, b); вне маски — по формуле, в маске 0; активен ли месяц). Формулы CARD разд. 2: пул t⁺ ≤ D, T = пул вне маски, ũ по T (обрезка ±4),
    гребень λ = 0,25 на наклоне, ln A = clip(h_R; min_T h, max_T h) − ln mean_T e^h."""
    from models_v2.s18 import r_loss as RL
    d, tp, mk = D["d"], D["tp"], D["mask_hr"]
    P = np.asarray(RL.pool_of("CK", None, D["x"], a), int)
    lnA = np.zeros(b - a)
    if len(P) < 630:
        return lnA, False
    u = D["delta"] if var == "hr1" else D["k1"]
    assert tp[P].max() <= d[a], "пул оракула: t⁺ > D"
    T = P[~mk[P]]
    R = np.arange(a, b)
    okR = ~mk[R]
    XT, XR = _std(u[T][:, None], u[R[okR]][:, None])
    e = np.log(D["rv"][T] / D["F0"][T])
    th = np.linalg.solve(XT.T @ XT / len(T) + np.diag([0.0, 2.0 * lam1]), XT.T @ e / len(T))
    hT, hR = XT @ th, XR @ th
    cm = float(hT.max())
    m = cm + float(np.log(np.mean(np.exp(hT - cm))))
    lnA[okR] = np.clip(hR, hT.min(), hT.max()) - m
    return lnA, True


def months(D: dict):
    from models_v2.s16 import x1_ya_walk as YA
    pos = YA.month_starts(D["x"]["d"])
    return list(zip(pos, pos[1:] + [len(D["d"])]))


def active_months(D: dict) -> list:
    from models_v2.s18 import r_loss as RL
    return [(a, b) for a, b in months(D) if len(RL.pool_of("CK", None, D["x"], a)) >= 630]
