"""Помощник тестов AM-FEAT (S_AM_SPEC разд. 10, AM_AUDIT разд. 1.2): загрузка боевого `am_feat` или копии-мутанта (AM_FEAT_PATH),
независимый эталон окна в часах активности (написан тестировщиком, не импортирует код автора), снимок файлов.
Ничего не пишет в data/, docs/, реестр, CHECKPOINT (класс № 145)."""
import hashlib
import importlib
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WATCH = [ROOT / "data/regen/harj_struct", ROOT / "data/regen/harj_x1", ROOT / "docs/otchety/harj_struct", ROOT / "docs/otchety/harj_x1"]
if os.environ.get("AM_WATCH_EXTRA"):
    WATCH.append(Path(os.environ["AM_WATCH_EXTRA"]))
MUT = os.environ.get("AM_FEAT_PATH")
_cache = {}


def mod():
    if "m" not in _cache:
        if MUT:
            spec = importlib.util.spec_from_file_location("models_v2.s18.am_feat", MUT)
            m = importlib.util.module_from_spec(spec)
            sys.modules["models_v2.s18.am_feat"] = m
            spec.loader.exec_module(m)
            _cache["m"] = m
        else:
            _cache["m"] = importlib.import_module("models_v2.s18.am_feat")
    return _cache["m"]


def ref(x, a, seg, L):
    """Эталон AM_AUDIT 1.2 п. 5–7: τ_{d,s} = Σ_{i=s+1..d} a_i, w = min(1, max(0, L − τ)); окно — в сегменте d, X_s конечен;
    X^A определён там же, где календарное окно L (набор L строк сегмента без NaN). span = число сессий с w > 0;
    trunc = touch — окно «упирается» в начало сегмента: первая сессия сегмента входит с весом > 0, в том числе дробным (критерий аудита
    разд. 3.2: 34 даты D_M, 2022-04-29…2022-06-22 включительно). Выход по NaN-голове ряда флагом не считается."""
    x, a, seg = (np.asarray(v, float) for v in (x, a, seg))
    n = len(x)
    out, span, trunc, touch = np.full(n, np.nan), np.zeros(n, int), np.zeros(n, bool), np.zeros(n, bool)
    for d in range(n):
        lo = d - L + 1
        if lo < 0 or len(set(seg[lo:d + 1])) != 1 or not np.isfinite(x[lo:d + 1]).all():
            continue
        s, tau, num, den, by_w = d, 0.0, 0.0, 0.0, False
        while s >= 0 and seg[s] == seg[d] and np.isfinite(x[s]):
            w = min(1.0, max(0.0, L - tau))
            if w <= 0.0:
                by_w = True
                break
            num, den, tau, s = num + w * x[s], den + w, tau + a[s], s - 1
        out[d], span[d] = num / den, d - s
        edge = (not by_w) and (s < 0 or seg[s] != seg[d])  # окно дошло до первой строки сегмента с весом > 0
        touch[d] = edge
        trunc[d] = edge
    return out, span, trunc, touch


def snapshot(dirs=None):
    h = {}
    for d in (dirs or WATCH):
        for p in sorted(Path(d).rglob("*")):
            if p.is_file():
                h[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.stat().st_size < 60_000_000 else str(p.stat().st_size)
    return h
