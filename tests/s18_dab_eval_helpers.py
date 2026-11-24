"""AB, тестировщик Т-В: общее для `tests/test_s18_dab_eval*.py`, `tests/test_s18_dab_doc*.py` (тестов в файле нет).
- `world(seed, hat)` — синтетический мир формата CARD разд. 5 (600 дат, 6 активных месяцев, 24.02.2022 ровно одна дата); seeds 49900…; `fr` проходит `dab_rule.series_bad`.
- `mutant(name, pairs, tag)` — копия `models_v2/s18/<name>.py` в scratchpad `tv/` с заменами; `__file__` — оригинала (sha кода); нет якоря — RuntimeError (ошибка теста, не «поймано»).
- `tol()` — контекст: `w15_bound.TOL_THR = 1e9` (на синтетике пороги OSNOVA не сходятся); значение возвращается при выходе (№ 43/52).
- `ctx()` — кэш: потери, прогнозы, `main_rows`/`act`/`coef`; `lres()` — результат `compute` (кэш); `make_root` — временный корень; независимые расчёты `ql`, `own_dm`, `own_holm`.
Реальной RV и боевых файлов нет."""
from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import math
import os
import sys
import tempfile
import types
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s18 import dab_eval as EV  # noqa: E402
from models_v2.s18 import dab_eval_t as T  # noqa: E402
from models_v2.s18 import dab_rule as DR  # noqa: E402
from models_v2.s18 import drg_rule as GR  # noqa: E402
from models_v2.s18 import w15_bound as B  # noqa: E402
from models_v2.s18 import w1_eval_tab as WT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "models_v2/s18"
_SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/tv")
MUT_DIR = Path(os.environ.get("DAB_TV_MUT_DIR") or (_SCR if _SCR.parent.exists() else Path(tempfile.gettempdir()) / "dab_tv"))
IDS, N_AB, N_UE, N_DR = DR.IDS, 1105, 1101, 1091
CAUGHT = (AssertionError, SystemExit, KeyError, ValueError, StopIteration, TypeError, IndexError)
NN, M, M0 = 600, 50, 6
HAT = {"AB-j": dict(a=[0.3, -0.2, 0.0, 1.0, 0.5, -0.4], b=[0.2, 0.0, -0.5, 0.1, -1.0, 0.3], c=[0] * 6),
       "AB-a": dict(a=[0.3, -0.2, 0.0, 1.0, 0.5, -0.4], b=[0] * 6, c=[0] * 6),
       "AB-b": dict(a=[0] * 6, b=[0.2, 0.0, -0.5, 0.1, -1.0, 0.3], c=[0] * 6),
       "AB-c": dict(a=[0] * 6, b=[0] * 6, c=[0.1, -0.05, 0.0, 0.2, 0.05, -0.1])}
ZERO = {k: {c: [0] * 6 for c in "abc"} for k in IDS}


def mutant(name: str, pairs, tag: str = ""):
    src = (S18 / (name + ".py")).read_text(encoding="utf-8")
    for old, new in pairs:
        if src.count(old) != 1:
            raise RuntimeError("якорь мутанта: %d вхождений: %r" % (src.count(old), old[:70]))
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


TILT = {"AB-j": 0.35, "AB-a": 0.25, "AB-b": 0.2, "AB-c": 0.0}                               # мир «strong»: AB тянет прогноз к rv — выигрыш у RG, малые p


def world(seed: int = 49900, hat=None, m0: int = M0, tilt=None) -> dict:
    hat = hat or HAT
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2021-06-01", periods=NN).values.astype("datetime64[ns]")
    assert (pd.DatetimeIndex(d) == pd.Timestamp("2022-02-24")).sum() == 1
    tp = np.append(d[1:], np.datetime64("2023-12-29", "ns"))
    rv = np.exp(rng.normal(0, 0.4, NN))
    top = GR.labels(d, tp, rv)["top"]
    W9 = np.exp(rng.normal(0, 0.3, NN))
    DRe = W9 * np.exp(rng.normal(0, 0.1, NN))
    RG = np.where(top, DRe, W9)
    mon = np.arange(NN) // M
    refit, act, fr = d[mon * M], mon >= m0, {}
    for i in IDS:
        h = {k: np.array(v + [0] * 20, float) for k, v in hat[i].items()}
        a, b, c = (h[k][np.maximum(mon - m0, 0)] * act for k in "abc")
        nz = act & ((a != 0) | (b != 0) | (c != 0))
        F = np.where(nz, RG * np.exp(0.5 * a + 0.3 * b * top + c), RG) if i != "AB-c" else np.where(nz, RG * np.exp(c), RG)
        if tilt:
            F = np.where(nz, F * (rv / F) ** tilt[i], F)
        f = pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, F=F, RG=RG, W9=W9, DRe=DRe, F_A=np.ones(NN), top=top, lnW=np.zeros(NN), lnM=np.zeros(NN), a_hat=a, b_hat=b, c_hat=c,
                              omega_a=np.where(act, 0.02, np.nan), omega_b=np.where(act, 0.03, np.nan), omega_c=np.where(act, 0.9, np.nan), n_pool=np.where(act, 700 + mon, 0).astype(np.int64),
                              n_inf=np.where(act, 650 + mon, 0).astype(np.int64), active=act, refit=refit, start=np.where(act, 0, -1).astype(np.int64), f_opt=np.where(act, 0.2, np.nan),
                              kkt=np.where(act, "grad", "-").astype(object), src=np.where(nz, "AB", "RG").astype(object)))
        fr[i] = f[list(DR.COLS)]
    K = {k: W9 * np.exp(rng.normal(0, 0.05, NN)) for k in ("K1", "K2", "K3")}
    return dict(d=d, tp=tp, rv=rv, W9=W9, DRe=DRe, RG=RG, K=K, fr=fr, shas={i: "sha_" + i for i in IDS}, inputs={"x": "y"}, S=act.copy(), N=N_AB, real=False, top=top)


def series_of(L: dict) -> tuple:
    """(F, ls, tp) мира: прогнозы 10 рядов, дневные потери, t⁺."""
    F = {i: L["fr"][i]["F"].to_numpy(float) for i in IDS}
    F.update({T.RGE: np.asarray(L["RG"], float), T.DRE: np.asarray(L["DRe"], float), T.W9: np.asarray(L["W9"], float), **{k: np.asarray(v, float) for k, v in L["K"].items()}})
    return F, WT.losses(L["rv"], F), pd.DatetimeIndex(L["tp"])


@functools.lru_cache(maxsize=None)
def ctx(kind: str = "base") -> dict:
    """kind: base (AB хуже RG, p большие), zero (оценки ≡ 0, ряды = RG), strong (AB лучше RG, малые p)."""
    L = {"base": lambda: world(), "zero": lambda: world(49901, ZERO), "strong": lambda: world(49902, tilt=TILT)}[kind]()
    F, ls, tp = series_of(L)
    with tol():
        main = T.main_rows(ls, tp, N_AB)
    coef = T.coef({i: L["fr"][i].reset_index(drop=True) for i in IDS})
    return dict(L=L, F=F, ls=ls, tp=tp, main=main, coef=coef, top=L["top"], S=L["S"], n=len(tp))


def ql(rv, F):
    r = np.asarray(rv, float) / np.asarray(F, float)
    return r - np.log(r) - 1.0


def lag(n: int) -> int:
    return int(math.ceil(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def own_dm(lb, lh, lg: int) -> float:
    """Односторонний p «h лучше b»: d = l_b − l_h, Бартлетт, своя формула."""
    d = np.asarray(lb, float) - np.asarray(lh, float)
    n, u = len(d), d - d.mean()
    v = float((u * u).sum()) / n
    for k in range(1, lg + 1):
        v += 2 * (1 - k / (lg + 1)) * float((u[k:] * u[:-k]).sum()) / n
    return 0.5 * math.erfc(d.mean() / math.sqrt(v / n) / math.sqrt(2))


def own_holm(p, N: int | None = None) -> np.ndarray:
    p = np.asarray(p, float)
    N = len(p) if N is None else N
    out, run = np.zeros(len(p)), 0.0
    for r, i in enumerate(np.argsort(p, kind="stable")):
        run = max(run, min(1.0, (N - r) * p[i]))
        out[i] = run
    return out


def make_root(L: dict, tmp, keyed: bool = True, admit: bool = True, verify: str | None = None, n_reg: int | None = None) -> tuple:
    """Временный корень + L с `reg`, `cp`; ключ `S.AB.eval` с sha рядов и sha кода — как пишет координатор."""
    ps = DR.Paths(Path(tmp))
    ps.doc.mkdir(parents=True)
    ps.ckpt.parent.mkdir(parents=True, exist_ok=True)
    reg = dict(n_base=N_UE, n=n_reg or N_AB, n_wide_base=3959, n_wide=3967, rows=4, ids=list(IDS))
    cp = {EV.KEY_REG: reg, "S.UE.registered": dict(reg, n=N_UE, ids=["UE-x", "UE-c", "UE-k"], rows=3), "S.W15.DR.registered": dict(reg, n=N_DR), "S.ZZ_T.registered": dict(reg, n=7000)}
    if keyed:
        cp[EV.KEY_EVAL] = dict(series_sha256=L["shas"], code_sha256=EV._sha_code(), written_at="2026-11-24 12:00:00")
    ps.ckpt.write_text(json.dumps(cp, indent=1, sort_keys=True), encoding="utf-8")
    ps.trials.write_text("id\nAB-j\n", encoding="utf-8")
    if admit:
        ps.admit.write_text(json.dumps(dict(v="dab-admit-1", admitted=True, fail=[], result={"b8": 0.1})), encoding="utf-8")
    if verify:
        (ps.doc / "VERIFY_AB.md").write_text("проверка\n", encoding="utf-8")
        (ps.doc / "VERIFY_STATUS.csv").write_text("team,verdict,files,note\nAB," + verify + ",VERIFY_AB.md,\n", encoding="utf-8")
    return ps, dict(L, reg=reg, cp=cp)


def snap(root) -> dict:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(root).rglob("*")) if p.is_file()}


@functools.lru_cache(maxsize=None)
def lres(kind: str = "base") -> dict:
    """`compute` на синтетике (кэш; один раз на процесс на вид мира): корень во временном каталоге процесса."""
    ps, L = make_root(ctx(kind)["L"], Path(tempfile.mkdtemp(prefix="dab_tv_")) / "root")
    with tol():
        return EV.compute(ps, L)
