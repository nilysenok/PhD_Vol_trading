"""W15-DR, тестировщик: общие помощники для `tests/test_s18_wdr_*.py` (тестов в этом файле нет).
- `mutant(tmp_path, mod, pairs)` — копия `models_v2/s18/<mod>.py` с заменами (old, new); отсутствие якоря — RuntimeError (ошибка теста, не «поймано»).
- Синтетические бары M10 (`make_bars`) и независимые оракулы на чистом Python (`ora_*`): без кода пилота.
- Мир для прохода (`world`): реальные календарь, W9-U1n и S-RCK читаются (read-only), признаки склада — СИНТЕТИЧЕСКИЕ (seed 85100); реальная RV заменяется сразу (`KS.with_rv`).
Seeds тестов: 85100 мир признаков; 85101 PIT; 85102 выброс; 85110…85114 нуль; 85120…85124 эффект; 85130… малые. Допуск 95100…95199 не вызывается; боевые FREEZE/ADMIT/CHECKPOINT не создаются."""
from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "models_v2/s18"
CAUGHT = (AssertionError, SystemExit)
_N = [0]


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
    sp = importlib.util.spec_from_file_location("mut_%s_%s_%d" % (mod, tag, _N[0]), f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    if hasattr(m, "ROOT"):
        m.ROOT = ROOT
    m.__file_copy__ = f
    return m


def guard_snapshot(paths=None) -> dict:
    """Сторож (№ 204 в, г): состояние боевых артефактов (существование и sha): FREEZE / ADMIT.* команды DR, реестр и ключи, выходы W15. Сравнивается «до» и «после» тестов модуля,
    а не требует отсутствия — законная заморозка / допуск координатора не краснят сторож."""
    import hashlib

    from models_v2.s18 import w1_reg as REG
    d = ROOT / "docs/otchety/harj_struct/W15/DR"
    ps = paths or [d / "FREEZE.json", d / "ADMIT.json", d / "ADMIT.lock", ROOT / "data/regen/harj_struct/W15", REG.CKPT, REG.TRIALS]
    out = {}
    for p in ps:
        p = Path(p)
        out[str(p)] = "нет" if not p.exists() else (hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else sorted(x.name for x in p.rglob("*")))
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


# ---------------------------------------------------------------- синтетические бары
def make_bars(days: int = 5, seed: int = 85130, flat: bool = False) -> pd.DataFrame:
    """52 бара основной сессии 10:00…18:40 на день; межбарные разрывы O_k ≠ C_{k−1}; ночные разрывы; H ≥ max(O, C), L ≤ min(O, C).
    flat=True — одинаковые единицы баров без разрывов (перестановочно инвариантный день)."""
    rng = np.random.default_rng(seed)
    out, lc = [], np.log(250.0)
    for di, day in enumerate(pd.bdate_range("2019-03-04", periods=days)):
        lc += rng.normal(0, 0.004)
        for k in range(52):
            t = day + pd.Timedelta(hours=10, minutes=10 * k)
            if flat:
                o, c = lc, lc + 0.001
                h, l = c + 0.0004, o - 0.0003
            else:
                o = lc + (rng.normal(0, 3e-4) if k else 0.0)
                c = o + rng.normal(0, 1e-3)
                h = max(o, c) + abs(rng.normal(0, 5e-4))
                l = min(o, c) - abs(rng.normal(0, 5e-4))
            out.append((t, math.exp(o), math.exp(h), math.exp(l), math.exp(c)))
            lc = c
    return pd.DataFrame(out, columns=["begin", "open", "high", "low", "close"])


def day_slices(bars: pd.DataFrame) -> list:
    d = bars["begin"].dt.normalize()
    return [bars[d == x].reset_index(drop=True) for x in sorted(d.unique())]


def ora_units(day: pd.DataFrame) -> tuple:
    """(o, r, a, b) по CARD разд. 2 на чистом Python: q_1 = ln O_1, q_k = ln C_{k−1}; r_1 = ln C_1/O_1, r_k = ln C_k/C_{k−1}; o_1 = 0."""
    O, H, L, C = ([math.log(float(v)) for v in day[c]] for c in ("open", "high", "low", "close"))
    q = [O[0]] + C[:-1]
    o = [0.0] + [O[k] - q[k] for k in range(1, len(O))]
    r = [C[0] - O[0]] + [C[k] - C[k - 1] for k in range(1, len(O))]
    a, b = [H[k] - q[k] for k in range(len(O))], [L[k] - q[k] for k in range(len(O))]
    return o, r, a, b


def ora_path(un: tuple, order) -> tuple:
    """Цикл по баровым позициям: C'_1 = r_1, H'_1 = a_1, L'_1 = b_1; j ≥ 2: ref = C'_{j−1}, H' = ref + a, L' = ref + b, C' = ref + r. -> (O', H', L', C') списками."""
    o, r, a, b = un
    O_, H_, L_, C_ = [], [], [], []
    ref = 0.0
    for j, k in enumerate(order):
        if j == 0:
            ref = 0.0
        O_.append(ref + (0.0 if j == 0 else o[k]))
        H_.append(ref + a[k])
        L_.append(ref + b[k])
        C_.append(ref + r[k])
        ref = C_[-1]
    return O_, H_, L_, C_


def ora_d(H, L) -> float:
    return 1e4 * (max(H) - min(L)) ** 2


def ora_d_prices(day: pd.DataFrame) -> float:
    return 1e4 * math.log(float(day["high"].max()) / float(day["low"].min())) ** 2


def ora_rv(day: pd.DataFrame) -> float:
    return 1e4 * math.fsum(x * x for x in ora_units(day)[1])


# ---------------------------------------------------------------- мир для прохода
_W: dict = {}


def syn_store(seed: int = 85100) -> dict:
    """Синтетический «склад»: даты = d из rck; u, dr, er — случайные положительные (u = dr − er); первые 40 дней и каждый 211-й — NaN во всех трёх (маска)."""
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
    return dict(dates=pd.DatetimeIndex(x["d"]), u=u, dr=dr, er=er, K=np.full(n, 52), rv=np.ones(n), D=dr, E=er, se=np.zeros(n))


def world(DW) -> dict:
    """Кадр прохода на синтетическом складе (реальные d, t⁺, W9, S-RCK читаются; реальная RV заменена NaN). Кэш по модулю не нужен — кадр не мутируется."""
    from models_v2.s18 import wk_syn as KS
    if "D" not in _W:
        _W["D"] = DW.frame(syn_store(), check=False)
    D = _W["D"]
    return KS.with_rv(D, np.full(len(D["F0"]), np.nan))


def copy_world(D: dict, **over) -> dict:
    C = dict(D, rv=D["rv"].copy(), F0=D["F0"].copy(), FR=D["FR"].copy(), Z={k: z.copy() for k, z in D["Z"].items()})
    C.update(over)
    return C
