"""RG, тестировщик T2: помощники для `tests/test_s18_drg_syn*.py` (тестов здесь нет).
Seeds тестов 42200…42299 (миры; допуск 42400…42499 не вызывается). Мутанты — копии модулей в scratchpad `rgt2/`; нет якоря — RuntimeError (ошибка теста, не «поймано»).
Боевые `RG/FREEZE.json`, `ADMIT.*` не создаются; сторож сверяет неизменность, а не отсутствие (№ 204 г)."""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "models_v2/s18"
RG = ROOT / "docs/otchety/harj_struct/DRE/RG"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/rgt2")
ARCH_DRE = ROOT / "data/regen/harj_struct/W15/DR/W15-DRe.parquet"
_N, _C = [0], {}


def mutant_src(mod: str, pairs=()) -> str:
    src = (S18 / (mod + ".py")).read_text(encoding="utf-8")
    for old, new in pairs:
        if old not in src:
            raise RuntimeError("якорь мутанта не найден: %r" % old)
        src = src.replace(old, new, 1)
    return src


def mutant(mod: str, pairs=(), tag: str = "m"):
    """Копия `models_v2/s18/<mod>.py` с заменами в scratchpad rgt2/, загруженная под уникальным именем."""
    SCR.mkdir(parents=True, exist_ok=True)
    f = SCR / ("%s_%s.py" % (mod, tag))
    f.write_text(mutant_src(mod, pairs), encoding="utf-8")
    _N[0] += 1
    sp = importlib.util.spec_from_file_location("rgt2_%s_%s_%d" % (mod, tag, _N[0]), f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def frame():
    if "D" not in _C:
        from models_v2.s18 import drg_syn as SYN
        _C["D"] = SYN.frame()
    return _C["D"]


def caught(fn) -> bool:
    """Мутант пойман, если проверка падает (AssertionError, отказ или любое исключение, но не молчаливое «ок»)."""
    try:
        fn()
    except BaseException as e:  # noqa: BLE001
        if isinstance(e, KeyboardInterrupt):
            raise
        return True
    return False


def expect_refuse(fn, what):
    try:
        fn()
    except SystemExit:
        return
    except Exception as e:  # noqa: BLE001
        raise AssertionError("%s: не отказ, а %r" % (what, e))
    raise AssertionError("%s: не отказано" % what)


def guard_snapshot() -> dict:
    from models_v2.s18 import w1_reg as REG
    ps = [RG / "FREEZE.json", RG / "ADMIT.json", RG / "ADMIT.lock", ROOT / "data/regen/harj_struct/DRE/RG", REG.CKPT, REG.TRIALS, RG / "REG.json", RG / "CARD.md"]
    return {str(p): "нет" if not p.exists() else (hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else sorted(x.name for x in p.rglob("*"))) for p in ps}


def _guard_gen():
    before = guard_snapshot()
    yield
    assert guard_snapshot() == before, "тесты изменили боевые FREEZE / ADMIT / реестр / REG.json / выходы RG"


guard = pytest.fixture(scope="module", autouse=True)(_guard_gen)


def lab_oracle(d, tp, v) -> np.ndarray:
    """Независимая метка «верх» (карточка разд. 2) на чистом Python: RV_d = v пары с t⁺ = d, история — пары с t⁺ < d (≥ 60), строго выше линейного квантиля 2/3."""
    d, tp, v = list(d), list(tp), [float(x) for x in v]
    out = []
    for i in range(len(d)):
        cur = [v[k] for k in range(len(tp)) if tp[k] == d[i]]
        hist = [v[k] for k in range(len(tp)) if tp[k] < d[i]]
        if len(cur) != 1 or len(hist) < 60 or not np.isfinite(cur[0]):
            out.append(False)
            continue
        h = sorted(hist)
        pos = (len(h) - 1) * 2.0 / 3.0
        lo = int(np.floor(pos))
        q = h[lo] + (h[min(lo + 1, len(h) - 1)] - h[lo]) * (pos - lo)
        out.append(cur[0] > q)
    return np.array(out, bool)


def rec(seed, q=None, q_G=None, q_GR=None, q_mu=1.0, fin=True, fp=True, kind="null", prop=()):
    """Синтетическая запись реализации (как `drg_syn.evaluate`) для проверки агрегаторов условий на известных ответах."""
    base = dict(W9=1.0, DRe=1.0, DRr=1.0, RGe=1.0, RGr=1.0, RGs=1.0)
    base.update(q or {})
    return dict(seed=seed, kind=kind, q=base, q_mu=q_mu, top_share=0.25, fin=fin, fp_gen=fp, fp_feat=fp, fp_build=fp, fp_star=None if kind != "hi" else fp,
                lat_match=None, prop=list(prop), q_G=q_G if q_G is not None else base["DRe"], q_GR=q_GR if q_GR is not None else base["DRr"])
