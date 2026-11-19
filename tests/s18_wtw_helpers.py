"""W15-TW, тестировщик: общие помощники для `tests/test_s18_wtw_*.py` (тестов в этом файле нет).
- `mutant(tmp_path, mod, pairs)` — копия `models_v2/s18/<mod>.py` с заменами (old, new); отсутствие якоря — RuntimeError (ошибка теста, не «поймано»).
- `syn_store` — СИНТЕТИЧЕСКИЙ склад (seed 85900): даты = d из rck, dr (= D/RV) случайный положительный, u и er — тоже; первые 40 дней и каждый 211-й — NaN (маска).
- `world(BW)` — кадр прохода на синтетическом складе без проверок sha (`frame(check=False)`); реальная RV заменена NaN сразу. Реальная RV для рядов TW не читается и не считается.
- `iso_*` — независимое решение месяца (свой BFGS + Ньютон) и независимый отбор окна: без кода команды.
Seeds тестов (85900…85999): 85900 склад; 85901 PIT; 85902 нуль; 85903 мир сдвига; 85904 выброс; 85905…85909 допуск-стенд (`wtw_chk`); 85910… малые.
Допуск 95900…95999 не вызывается (константы только читаются); боевые FREEZE / ADMIT / CHECKPOINT / ALL_TRIALS / склад / выходы TW не создаются (сторож № 204 г)."""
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
CAUGHT = (AssertionError, SystemExit)
TWD = ROOT / "docs/otchety/harj_struct/W15/TW"
TWOUT = ROOT / "data/regen/harj_struct/W15/TW"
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
    sp = importlib.util.spec_from_file_location("mut_%s_%s_%d" % (mod, tag, _N[0]), f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    if hasattr(m, "ROOT"):
        m.ROOT = ROOT
    m.__file_copy__ = f
    return m


def guard_snapshot(paths=None) -> dict:
    """Сторож (№ 204 в, г): состояние боевых артефактов TW (существование и sha): FREEZE / ADMIT.*, выходы `data/regen/harj_struct/W15/TW` (состав каталога), реестр и ключи.
    Сравнивается «до» и «после» тестов модуля, а не требует отсутствия — законная заморозка / допуск координатора не краснят сторож."""
    from models_v2.s18 import w1_reg as REG
    ps = paths or [TWD / "FREEZE.json", TWD / "ADMIT.json", TWD / "ADMIT.lock", TWOUT, REG.CKPT, REG.TRIALS]
    out = {}
    for p in ps:
        p = Path(p)
        out[str(p)] = "нет" if not p.exists() else (hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else sorted(str(x.relative_to(p)) for x in p.rglob("*")))
    return out


def _guard_gen():
    before = guard_snapshot()
    yield
    assert guard_snapshot() == before, "тесты изменили боевые FREEZE / ADMIT / реестр / выходы TW"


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


def syn_store(seed: int = 85900) -> dict:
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
    er[2000] = np.nan      # строка с конечным dr, но без er: маска DR общая (любой из u, dr, er не конечен)
    u[1500] = np.nan
    return dict(dates=pd.DatetimeIndex(x["d"]), u=u, dr=dr, er=er, K=np.full(n, 52), rv=np.ones(n), D=dr, E=er, se=np.zeros(n))


def world(BW) -> dict:
    """Кадр прохода на синтетическом складе (реальные d, t⁺, W9, S-RCK читаются; реальная RV заменена NaN). Кадр не мутируется — копии через `copy_world`."""
    from models_v2.s18 import wk_syn as KS
    if "D" not in _W:
        _W["D"] = BW.frame(syn_store(), check=False)
    D = _W["D"]
    return KS.with_rv(D, np.full(len(D["F0"]), np.nan))


def copy_world(D: dict, **over) -> dict:
    C = dict(D, rv=D["rv"].copy(), F0=D["F0"].copy(), FR=D["FR"].copy(), Z={k: z.copy() for k, z in D["Z"].items()})
    C.update(over)
    return C
