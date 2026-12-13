"""UE, тестировщик Т-В: общее для `tests/test_s18_due_eval*.py`, `tests/test_s18_due_doc*.py` (тестов в файле нет).
- `mutant(name, pairs, tag)` — копия `models_v2/s18/<name>.py` в scratchpad `tv/` с заменами; `__file__` — оригинала (sha кода, пути); нет якоря — RuntimeError (ошибка теста, не «поймано»).
- `tol()` — контекст: `w15_bound.TOL_THR = 1e9` (на синтетике пороги разд. 5.1 не сходятся); значение возвращается при выходе (№ 43/52); утечку ловит `test_s18_due_eval_iso.py`.
- `synth()` — синтетический мир (Т-А `world` + `due_rule.build`, seeds 49410…), прогнозы K1–K3, метки, 22 даты, z1; `make_root` — временный корень; `lres()` — результат `compute` (кэш).
- Независимые расчёты: `ql`, `own_dm` (Ньюи–Уэст своей формулой), `own_holm`. Реальной RV и боевых файлов нет."""
from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import sys
import tempfile
import types
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from s18_due_helpers import world  # noqa: E402  (Т-А: импорт, не правка)
from models_v2.s18 import due_rule as UR  # noqa: E402
from models_v2.s18 import w15_bound as B  # noqa: E402
from models_v2.s18 import w1_eval_tab as WT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "models_v2/s18"
_SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/tv")
MUT_DIR = Path(os.environ.get("DUE_TV_MUT_DIR") or (_SCR if _SCR.parent.exists() else Path(tempfile.gettempdir()) / "due_tv"))
IDS = UR.IDS
N_UE = 1101


def mutant(name: str, pairs, tag: str = ""):
    src = (S18 / (name + ".py")).read_text(encoding="utf-8")
    for old, new in pairs:
        if old not in src:
            raise RuntimeError("якорь мутанта не найден: %r" % old[:70])
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    f = MUT_DIR / ("%s__%s.py" % (name, hashlib.sha1((repr(pairs) + tag).encode()).hexdigest()[:8]))
    f.write_text(src, encoding="utf-8")
    m = types.ModuleType("models_v2.s18.%s_mut" % name)
    m.__file__ = str(S18 / (name + ".py"))
    exec(compile(src, str(f), "exec"), m.__dict__)
    return m


@contextlib.contextmanager
def tol():
    old = B.TOL_THR
    B.TOL_THR = 1e9
    try:
        yield
    finally:
        B.TOL_THR = old


def ql(rv, F):
    r = np.asarray(rv, float) / np.asarray(F, float)
    return r - np.log(r) - 1.0


def own_dm(lb, lh, lag: int) -> float:
    """Односторонний p «h лучше b»: d = l_b − l_h, Бартлетт, своя формула."""
    d = np.asarray(lb, float) - np.asarray(lh, float)
    n, u = len(d), d - d.mean()
    v = float((u * u).sum()) / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * float((u[k:] * u[:-k]).sum()) / n
    import math
    return 0.5 * math.erfc(d.mean() / math.sqrt(v / n) / math.sqrt(2))


def own_holm(p, N: int | None = None) -> np.ndarray:
    p = np.asarray(p, float)
    N = len(p) if N is None else N
    out, run = np.zeros(len(p)), 0.0
    for r, i in enumerate(np.argsort(p, kind="stable")):
        run = max(run, min(1.0, (N - r) * p[i]))
        out[i] = run
    return out


@functools.lru_cache(maxsize=None)
def synth(zero: bool = False) -> dict:
    """zero — мир с x ≡ 0 (rv ≪ прогнозов: β̂ = ĉ = 0, все три ряда UE = RG побитно). Мир n = 1250 (seed 49410…, 24.02.2022 ровно одна дата t⁺); ряды UE — `due_rule.build`; K1–K3 — W9·exp(шум); метки RG; 22 даты; z1."""
    for seed in range(49410, 49430):
        D = world(seed, n=1250, start="2019-01-01", zero_x=zero)
        if int((pd.DatetimeIndex(D["tp"]) == pd.Timestamp("2022-02-24")).sum()) == 1:
            break
    else:
        raise RuntimeError("нет мира с 24.02.2022")
    fr = UR.build(D["d"], D["tp"], D["rv"], D["W9"], D["DRe"], D["RG"])
    rng, n = np.random.default_rng(49440), len(D["d"])
    K = {k: D["W9"] * np.exp(s * rng.standard_normal(n)) for k, s in (("K1", 0.3), ("K2", 0.25), ("K3", 0.2))}
    F = {"UE-x": fr["UE-x"]["F"].to_numpy(float), "UE-c": fr["UE-c"]["F"].to_numpy(float), "UE-k": fr["UE-k"]["F"].to_numpy(float), "RG-e": D["RG"], "W15-DRe": D["DRe"], "W9-U1n": D["W9"], **K}
    ls = WT.losses(D["rv"], F)
    tp = pd.DatetimeIndex(D["tp"])
    lab = np.where(rng.random(n) < 0.3, "верх", np.where(rng.random(n) < 0.1, "нет RV_d", "не верх")).astype(object)
    z1 = rng.standard_normal(n)
    z1[3] = np.nan
    return dict(D=D, fr=fr, K=K, F=F, ls=ls, tp=tp, lab=lab, z1=z1, or_days=pd.DatetimeIndex(np.sort(rng.choice(tp.to_numpy(), 22, replace=False))), n=n)


def cp_of(shas: dict) -> dict:
    ok = dict(n_base=1098, n=N_UE, n_wide_base=3953, n_wide=3959, rows=3, ids=list(IDS))
    return {"S.UE.registered": ok, "S.RG.registered": dict(ok, n=1098, ids=["RG-e", "RG-r", "RG-s"]), "S.W15.DR.registered": dict(ok, n=1091), "S.ZZ_T.registered": dict(ok, n=7000),
            "S.UE.eval": dict(series_sha256=dict(shas), code_sha256={}, written_at="23.11.2026 15:00:00")}


def make_L(s: dict | None = None, **over) -> dict:
    s = s or synth()
    D, shas = s["D"], {i: hashlib.sha256(i.encode()).hexdigest() for i in IDS}
    cp = cp_of(shas)
    L = dict(D, tp=D["tp"], K=s["K"], fr=s["fr"], shas=shas, inputs={"synthetic": "0" * 64}, z1=s["z1"], lab=s["lab"], or_days=s["or_days"], N=N_UE, reg=cp["S.UE.registered"], cp=cp)
    L.update(over)
    return L


def make_root(tmp, admitted: bool = True, L: dict | None = None) -> UR.Paths:
    r = Path(tmp)
    h, u = r / "docs/otchety/harj_x1", r / "docs/otchety/harj_struct/DRE/UE"
    h.mkdir(parents=True)
    u.mkdir(parents=True)
    (r / "data/regen/harj_struct/DRE/UE").mkdir(parents=True)
    (h / "CHECKPOINT.json").write_text(json.dumps((L or make_L())["cp"], indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    (h / "ALL_TRIALS.csv").write_text("id,name\nUE-x,a\nUE-c,b\nUE-k,c\n", encoding="utf-8")
    if admitted:
        (u / "ADMIT.json").write_text(json.dumps({"v": "due-admit-1", "admitted": True, "fail": {}, "diag": {"b8": 0.1}}), encoding="utf-8")
    return UR.Paths(r)


def snap(root) -> dict:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(root).rglob("*")) if p.is_file()}


@functools.lru_cache(maxsize=None)
def lres() -> dict:
    """compute на синтетике (кэш; один раз на процесс): корень во временном каталоге процесса."""
    from models_v2.s18 import due_eval as EV
    root = Path(tempfile.mkdtemp(prefix="due_tv_")) / "root"
    ps = make_root(root)
    with tol():
        return EV.compute(ps, make_L())
