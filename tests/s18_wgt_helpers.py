"""W13-GT, тестировщик: общие помощники для `tests/test_s18_wgt_*.py` (тестов в этом файле нет).
- Модули `wgt_{core,syn,pre,chk,run}` — `K, S, P, CH, RUN`. Мутанты: переменная `WGT_MUT_DIR` — каталог с копиями `wgt_*.py` (вне дерева); при заданной переменной ВСЕ пять модулей
  перезагружаются из каталога (нет копии — из дерева) под теми же именами, поэтому мутант виден всем остальным модулям.
- Независимый оракул `ref_chain` — цепочка GT по CARD.md разд. 2 на чистом Python (math, без кода пилота). `mini` — малые синтетические входы. `ell` — QLIKE.
- Seeds тестов — только 93400–93499; настроечные и проверочные (93600–93999) не вызываются. Реальная RV не читается (кроме одного теста `nest`, ветка dl, только чтение).
- Боевые `GT/FREEZE.json`, `ADMIT.*`, `W13/GT` не создаются: пути модулей подменяются на tmp (`patch_paths`)."""
import importlib
import importlib.util
import math
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402,F401  (первым, № 152)

ROOT = Path(__file__).resolve().parents[1]
PKG = "models_v2.s18"
MUT = os.environ.get("WGT_MUT_DIR")
SLOW = os.environ.get("WGT_SLOW") == "1"
NAMES = ("core", "syn", "pre", "chk", "run")
SEEDS = (93400, 93401, 93402, 93403)


def modpath(n: str) -> Path:
    p = Path(MUT) / ("wgt_%s.py" % n) if MUT else None
    return p if p is not None and p.exists() else ROOT / "models_v2/s18" / ("wgt_%s.py" % n)


def _load():
    pkg = importlib.import_module(PKG)
    if MUT:
        for n in NAMES:
            full = PKG + ".wgt_" + n
            spec = importlib.util.spec_from_file_location(full, modpath(n))
            m = importlib.util.module_from_spec(spec)
            sys.modules[full] = m
            setattr(pkg, "wgt_" + n, m)
            spec.loader.exec_module(m)
    return [importlib.import_module(PKG + ".wgt_" + n) for n in NAMES]


K, S, P, CH, RUN = _load()
_INP = {}


def inp() -> dict:
    if "i" not in _INP:
        _INP["i"] = K.inputs_syn()
    return _INP["i"]


_W = {}


def world(w: str, seed: int, k: int = 2) -> tuple:
    """(мир, контроль, проход GT «g») — кэш."""
    key = (w, seed, k)
    if key not in _W:
        i = inp()
        m = S.make(w, i, k, seed)
        c = S.ctrl(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], i["gap"])
        o = K.pass_(m["Y"], m["Bt"], m["Ct"], i["s"], i["d"], i["tp"], c["kappa"], c["on"], c["eta"], c["a0"], c["a1"], "g")
        _W[key] = (m, c, o)
    return _W[key]


def ell(Y, F):
    r = np.asarray(Y, float) / np.asarray(F, float)
    return r - np.log(r) - 1.0


def issue_ind(B, C, pi, kappa, on):
    """Независимый выпуск: F = exp((1−π)ln B + π ln C)·exp(κ·on)."""
    X = np.exp((1.0 - np.asarray(pi, float)) * np.log(B) + np.asarray(pi, float) * np.log(C))
    return X, np.where(np.asarray(on, bool), X * np.exp(kappa), X)


def mini(n=60, seed=93410, gaps=True):
    """Малые синтетические входы: d, tp (t⁺ = следующий или через один день), s, B, C, κ, on, η (первые NaN), α, Y = F·Z."""
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2020-01-01", periods=n + 5).to_numpy("datetime64[ns]")
    step = np.where(rng.random(n) < 0.25, 2, 1) if gaps else np.ones(n, int)
    tp = d[np.minimum(np.arange(n) + step, n + 4)]
    d = d[:n]
    s = rng.integers(0, 2, n)
    B = np.exp(rng.normal(0, 0.3, n))
    C = B * np.exp(rng.normal(0, 0.25, n))
    on = rng.random(n) < 0.3
    kap = np.where(on, rng.uniform(0.05, 0.3, n), 0.0)
    eta = rng.uniform(1.0, 8.0, n)
    eta[:3] = np.nan
    a0, a1 = rng.choice([0.01, 0.02, 0.05], n), rng.choice([0.01, 0.02, 0.05], n)
    Z = np.exp(0.5 * rng.standard_normal(n) - 0.125)
    pi_t = np.where(s == 0, 0.75, 0.3)
    F = issue_ind(B, C, pi_t, kap, on)[1]
    return dict(Y=F * Z, B=B, C=C, s=s, d=d, tp=tp, kappa=kap, on=on, eta=eta, a0=a0, a1=a1)


def call(K_, m, signal="g", **over):
    a = dict(m, **over)
    return K_.pass_(a["Y"], a["B"], a["C"], a["s"], a["d"], a["tp"], a["kappa"], a["on"], a["eta"], a["a0"], a["a1"], signal)


def _expit(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def _logit(p):
    return math.log(p / (1.0 - p))


def ref_chain(Y, B, C, s, d, tp, kappa, on, eta, a0, a1, signal="g") -> dict:
    """Цепочка GT по CARD.md разд. 2: пара j входит в день i, когда t⁺_j ≤ d_i; сигнал по ВЫПУЩЕННОМУ F_j; цепочка s_j; η_i; α_i; π_i после учёта пар дня; F_i = X·e^κ при on."""
    n = len(Y)
    order = sorted(range(n), key=lambda j: (tp[j], j))
    lg, ptr = [0.0, 0.0], 0
    out = {k: np.full(n, np.nan) for k in ("pi", "pi0", "pi1", "F_issued", "g", "step")}
    out["n_new"] = np.zeros(n, int)
    for i in range(n):
        new = []
        while ptr < n and tp[order[ptr]] <= d[i]:
            new.append(order[ptr])
            ptr += 1
        a = (a0[i], a1[i])
        e = eta[i] if math.isfinite(eta[i]) else 0.0
        st = 0.0
        for j in new:
            assert j < i
            if signal == "g":
                g = (1.0 - Y[j] / out["F_issued"][j]) * (math.log(C[j]) - math.log(B[j]))
            else:
                qc, qm = Y[j] / C[j], Y[j] / B[j]
                g = (qc - math.log(qc) - 1.0) - (qm - math.log(qm) - 1.0)
            out["g"][j] = g
            st -= e * g
            k = int(s[j])
            lg[k] -= e * g
            lg[k] = _logit((1.0 - a[k]) * _expit(lg[k]) + a[k] / 2.0)
        p0, p1 = _expit(lg[0]), _expit(lg[1])
        p = (p0, p1)[int(s[i])]
        X = math.exp((1.0 - p) * math.log(B[i]) + p * math.log(C[i]))
        out["pi0"][i], out["pi1"][i], out["pi"][i], out["step"][i], out["n_new"][i] = p0, p1, p, st, len(new)
        out["F_issued"][i] = X * math.exp(kappa[i]) if on[i] else X
    return out


def close(a, b, tol=1e-11):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True))


def patch_paths(mp, tmp, files=None):
    """Подмена боевых путей модуля `wgt_chk` на tmp: ADMIT/LOCK/FREEZE/TUNE и список фиксации."""
    mp.setattr(CH, "OUTD", tmp)
    for k in ("ADMIT", "LOCK", "FREEZE", "TUNE"):
        mp.setattr(CH, k, tmp / {"ADMIT": "ADMIT.json", "LOCK": "ADMIT.lock", "FREEZE": "FREEZE.json", "TUNE": "TUNE.json"}[k])
    for fn in (CH.freeze, CH.freeze_diff):      # `path=FREEZE` связан при определении функции — без подмены тест записал бы боевой FREEZE.json (инцидент 18.11 23:43, файл удалён)
        mp.setattr(fn, "__defaults__", (tmp / "FREEZE.json",))
    if files is not None:
        mp.setattr(CH, "FILES_FIX", files)


REAL_GT = ROOT / "docs/otchety/harj_struct/GT"
REAL_OUT = ROOT / "data/regen/harj_struct/W13/GT"


ADMIT_COMMIT = "4576a5b2"           # законный допуск GT 19.11: эталон sha трёх боевых файлов
GUARDED = ("FREEZE.json", "ADMIT.json", "ADMIT.lock")
NO_FILE = "нет файла"


def _sha(p: Path) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else NO_FILE


def committed_sha(name: str) -> str:
    """sha256 файла GT/<name> из коммита ADMIT_COMMIT (`git show`, только чтение)."""
    import hashlib
    import subprocess
    r = subprocess.run(["git", "show", "%s:docs/otchety/harj_struct/GT/%s" % (ADMIT_COMMIT, name)], cwd=ROOT, capture_output=True, check=True)
    return hashlib.sha256(r.stdout).hexdigest()


def snapshot(gt: Path = REAL_GT) -> dict:
    return {n: _sha(gt / n) for n in GUARDED}


SNAP = snapshot()                   # до тестов (импорт помощника — при сборе)
COMMITTED = {n: committed_sha(n) for n in GUARDED}


def violations(gt: Path = REAL_GT, out: Path = REAL_OUT, snap: dict = None, committed: dict = None) -> list:
    """Нарушения сторожа: файл GT изменён/создан/удалён относительно снимка до тестов, не равен закоммиченному в ADMIT_COMMIT, либо создан выход W13/GT."""
    snap = SNAP if snap is None else snap
    committed = COMMITTED if committed is None else committed
    bad = []
    for n in GUARDED:
        now = _sha(gt / n)
        if now != snap[n]:
            bad.append("%s: снимок до тестов %s, сейчас %s" % (n, snap[n][:8], now[:8]))
        if now != committed[n]:
            bad.append("%s: не равен закоммиченному в %s (%s, сейчас %s)" % (n, ADMIT_COMMIT, committed[n][:8], now[:8]))
    if out.exists():
        bad.append("выход %s создан" % out)
    return bad


def real_artifacts() -> list:
    """Нарушения боевых артефактов GT (пусто = тесты их не трогали); сторож проверяет неизменность, а не отсутствие."""
    return violations()
