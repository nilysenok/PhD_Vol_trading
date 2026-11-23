"""UE, тестировщик Т-Б (не автор): помощники для `tests/test_s18_due_syn*.py` (тестов здесь нет).
Seeds тестов 49400…49499 (SEEDS.md); 49500…49694 не используются: сторож проверяется вызовами, которые отказывают до генерации, ловушкой на `gen` / `KS` и чистой `guard`.
Мутанты — копии модулей в scratchpad `ut_b/`; нет якоря — RuntimeError (ошибка теста, не «поймано»). Реальная RV не читается.
Боевые `UE/FREEZE.json`, `ADMIT.*`, REG.json, реестр, ключи, выходы UE сверяются снимком до/после (№ 204 г), а не отсутствием."""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "models_v2/s18"
UE = ROOT / "docs/otchety/harj_struct/DRE/UE"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/ut_b")
ARCH_DRE = ROOT / "data/regen/harj_struct/W15/DR/W15-DRe.parquet"
S0, BETA_UE, C_C, N_S = 0.5, 0.35, 0.05, 1548
SEEDS = dict(null=49400, ue=49401, rev=49402, c=49403, w0w=49404, pit=49405, pit2=49406, pre_null=49400, pre_ue=49401, pre_pit=49402, pre_rev=49403, pre_c=49404, pre_w0w=49405)
_N, _C = [0], {}


def mutant_src(mod: str, pairs=()) -> str:
    src = (S18 / (mod + ".py")).read_text(encoding="utf-8")
    for old, new in pairs:
        if old not in src:
            raise RuntimeError("якорь мутанта не найден: %r" % old)
        src = src.replace(old, new, 1)
    return src


def mutant(mod: str, pairs=(), tag: str = "m"):
    """Копия `models_v2/s18/<mod>.py` с заменами в scratchpad ut_b/, загруженная под уникальным именем."""
    SCR.mkdir(parents=True, exist_ok=True)
    _N[0] += 1
    f = SCR / ("%s_%s_%d.py" % (mod, tag, _N[0]))
    f.write_text(mutant_src(mod, pairs), encoding="utf-8")
    sp = importlib.util.spec_from_file_location("ut_b_%s_%s_%d" % (mod, tag, _N[0]), f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def frame() -> dict:
    if "D" not in _C:
        from models_v2.s18 import due_syn as SY
        _C["D"] = SY.frame()
    return _C["D"]


def world(kind: str, seed: int) -> dict:
    """Кэш одной реализации честного кода: Y, mu, g, P, rec (`evaluate(keep=…)`)."""
    if (kind, seed) not in _C:
        from models_v2.s18 import due_syn as SY
        keep = {}
        keep["rec"] = SY.evaluate(frame(), kind, seed, keep=keep)
        _C[(kind, seed)] = keep
    return _C[(kind, seed)]


def caught(fn) -> bool:
    """Мутант пойман, если проверка падает (AssertionError, отказ или любое исключение), не молчаливое «ок»."""
    try:
        fn()
    except BaseException as e:  # noqa: BLE001
        if isinstance(e, KeyboardInterrupt):
            raise
        if os.environ.get("DUE_DIAG"):
            print("DIAG %s: %s" % (type(e).__name__, str(e)[:110].replace("\n", " ")))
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


def sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ("каталог:%s" % sorted(x.name for x in p.rglob("*")) if p.exists() else "нет")


def guard_snapshot() -> dict:
    ps = [UE / n for n in ("FREEZE.json", "ADMIT.json", "ADMIT.lock", "REG.json", "CARD.md", "SEEDS.md", "STAT_PLAN.md")]
    ps += [ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv", ROOT / "data/regen/harj_struct/R/rck.parquet", ROOT / "data/regen/harj_struct/DRE/UE"]
    return {str(p): sha(p) for p in ps}


def _guard_gen():
    before = guard_snapshot()
    yield
    assert guard_snapshot() == before, "тесты изменили боевые FREEZE / ADMIT / REG / реестр / ключи / выходы UE"


guard = pytest.fixture(scope="module", autouse=True)(_guard_gen)


def qlike(Y, F, S=None) -> float:
    Y, F = np.asarray(Y, float), np.asarray(F, float)
    if S is not None:
        Y, F = Y[np.asarray(S, bool)], F[np.asarray(S, bool)]
    u = Y / F
    return float(np.mean(u - np.log(u) - 1.0))


def ref_x(d, tp, Y, W9, DRe) -> np.ndarray:
    """Независимый x: пара сессии d_i — единственная строка k < i с t⁺_k = d_i (словарь по равенству), x = max(0, ln(Y_k / max(W9_k, DRe_k))); нет пары / нет Y_k → NaN."""
    pos = {int(t): k for k, t in enumerate(np.asarray(tp, "datetime64[ns]").view(np.int64))}
    dd, out = np.asarray(d, "datetime64[ns]").view(np.int64), np.full(len(d), np.nan)
    for i in range(len(d)):
        k = pos.get(int(dd[i]))
        if k is not None and k < i and np.isfinite(Y[k]):
            out[i] = max(0.0, float(np.log(np.float64(Y[k]) / max(float(W9[k]), float(DRe[k])))))
    return out


def lab_oracle(d, tp, v) -> np.ndarray:
    """Независимая метка «верх» (CARD RG): RV_d = v пары с t⁺ = d, история — пары с t⁺ < d (≥ 60), строго выше линейного квантиля 2/3."""
    d, tp, v = np.asarray(d), np.asarray(tp), np.asarray(v, float)
    out = np.zeros(len(d), bool)
    for i in range(len(d)):
        cur, hist = v[tp == d[i]], np.sort(v[tp < d[i]])
        if len(cur) != 1 or len(hist) < 60 or not np.isfinite(cur[0]):
            continue
        pos = (len(hist) - 1) * 2.0 / 3.0
        lo = int(np.floor(pos))
        q = hist[lo] + (hist[min(lo + 1, len(hist) - 1)] - hist[lo]) * (pos - lo)
        out[i] = cur[0] > q
    return out


def same(a, b) -> bool:
    return np.ascontiguousarray(a, float).tobytes() == np.ascontiguousarray(b, float).tobytes()


def feq(a, b) -> bool:
    """Побитно, NaN на тех же местах."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.array_equal(np.isnan(a), np.isnan(b))) and same(a[~np.isnan(a)], b[~np.isnan(b)])


class Computed(Exception):
    """Ловушка: мир или кадр посчитаны, хотя сторож обязан был отказать до генерации."""


def _trap(*a, **k):
    raise Computed("сторож не отказал до генерации")


def trap(mp, M):
    """В модуле `due_syn` (или мутанте) `gen` и `KS` — ловушки (monkeypatch): честный `world` с seed допуска без флага отказывает SystemExit до них."""
    mp.setattr(M, "gen", _trap)
    mp.setattr(M, "KS", SimpleNamespace(null=_trap, with_rv=_trap, S0=S0, qlike=_trap))
    return M


def rec(seed, q=None, q_mu=0.5, fin=True, fp=True, rg=(), n_xfin=N_S, n_S=N_S, kind="null", mb_pos=0.5, bs_mean=0.3, above=0.1):
    """Запись реализации (как `due_syn.evaluate`) для проверки агрегаторов условий на известных ответах."""
    base = dict(W9=1.0, DRe=1.0, RG=1.0, x=1.0, c=1.0, k=1.0)
    base.update(q or {})
    return dict(seed=seed, kind=kind, q=base, q_mu=q_mu, fin=fin, months=75, mb_pos=mb_pos, bs_mean=bs_mean, n_S=n_S, n_xfin=n_xfin, above=above, rg=list(rg),
                fp=dict(DRe=True, lab=True, x=True, RG=True) if fp is True else fp)
