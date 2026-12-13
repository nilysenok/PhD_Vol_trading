"""Помощник тестов TA-CORE (S_TA_SPEC разд. 2–4, 8, 10; TA_AUDIT разд. 1.2): загрузка боевого `ta_core` или копии-мутанта (TA_CORE_PATH),
независимые эталоны (рекурсия — `ta_spec_chk.ta_pass_ref`/`ta_run_ref`; ā и b — из спецификации, своими руками), синтетика Y = F_S-RCK·Z, снимок файлов.
Ничего не пишет в data/, docs/, реестр, CHECKPOINT (класс № 145)."""
import hashlib
import importlib
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RCK = ROOT / "data/regen/harj_struct/R/rck.parquet"
ACT = ROOT / "data/regen/harj_struct/AM/act.parquet"
WATCH = [ROOT / "data/regen/harj_struct", ROOT / "docs/otchety/harj_struct", ROOT / "docs/otchety/harj_x1"]
if os.environ.get("TA_WATCH_EXTRA"):  # каталог scratchpad, куда пишет мутант TA-M10
    WATCH.append(Path(os.environ["TA_WATCH_EXTRA"]))
MUT = os.environ.get("TA_CORE_PATH")
KINDS = ("TA1", "TA", "TAC", "TAX", "TAP")
GRID, VAL, BS = (0.01, 0.02, 0.05), 126, (0.0, -0.25, 0.25, -0.5, 0.5)
_cache = {}


def mod():
    if "m" not in _cache:
        if MUT:
            spec = importlib.util.spec_from_file_location("models_v2.s18.ta_core", MUT)
            m = importlib.util.module_from_spec(spec)
            sys.modules["models_v2.s18.ta_core"] = m
            spec.loader.exec_module(m)
            _cache["m"] = m
        else:
            _cache["m"] = importlib.import_module("models_v2.s18.ta_core")
    return _cache["m"]


def rck():
    if "rck" not in _cache:
        _cache["rck"] = pd.read_parquet(RCK)
    return _cache["rck"]


def inp_real():
    """Входы ta_core без RV (боевая функция), копия словаря с копиями массивов."""
    if "inp" not in _cache:
        _cache["inp"] = mod().inputs(None)
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in _cache["inp"].items()}


def synth_y(seed: int = 777):
    """Y = F_S-RCK·Z; Z = `iv_syn.noise` (как в C.G2): единственный источник потерь синтетики."""
    from models_v2.s18 import iv_syn
    z = iv_syn.noise(np.random.default_rng(np.random.SeedSequence([20261114, 269, seed])), len(rck()), "cal")
    return rck()["F"].to_numpy(float) * z


def watch() -> list:
    """Что `--check*` могли бы записать (узко: параллельные агенты пишут в другие файлы harj_struct): весь TA/, CHECKPOINT, реестр, S_TA_*, входы разд. 10."""
    hs = ROOT / "docs/otchety/harj_struct"
    fixed = [ROOT / "data/regen/harj_struct/TA", ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv", RCK, ACT,
             ROOT / "data/regen/harj_deep/E1/x1.parquet", ROOT / "data/fwd/models/new/x1.parquet", ROOT / "data/regen/harj_x1/W5/w5g.parquet"]
    return fixed + sorted(hs.glob("S_TA_*")) + ([Path(os.environ["TA_WATCH_EXTRA"])] if os.environ.get("TA_WATCH_EXTRA") else [])


def snapshot(roots=None) -> str:
    """sha256 содержимого + mtime_ns + размер каждого файла (каталог — рекурсивно); отсутствующий путь входит в хэш как «нет» (создание файла меняет снимок)."""
    h = hashlib.sha256()
    for r in roots or watch():
        r = Path(r)
        files = sorted(p for p in r.rglob("*") if p.is_file()) if r.is_dir() else [r] if r.is_file() else []
        h.update(str(r).encode() + b"|%d|" % len(files))
        for p in files:
            if p.suffix != ".pyc":
                st = p.stat()
                h.update(str(p).encode() + hashlib.sha256(p.read_bytes()).digest() + b"%d:%d" % (st.st_mtime_ns, st.st_size))
    return h.hexdigest()


def ql(rv, f):
    r = np.asarray(rv, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def month_start_idx(d):
    """Индексы первых торговых дней месяцев (по D_M)."""
    t = pd.DatetimeIndex(d)
    key = t.year * 100 + t.month
    return np.flatnonzero(np.r_[True, key[1:] != key[:-1]])


def closed_by(tp, day):
    """Пары, закрытые к дню (t⁺ ≤ day), в порядке t⁺ (стабильно)."""
    tp = np.asarray(tp)
    order = np.argsort(tp, kind="stable")
    return order[tp[order] <= day]


def abar_ref(a, s, d, tp):
    """ā_{k,m} (S_TA_SPEC разд. 2): среднее a_{t⁺} по последним VAL закрытым парам состояния k на первый торговый день месяца; пар нет — 1."""
    n = len(a)
    out = np.ones((n, 2))
    ms = list(month_start_idx(d)) + [n]
    for b0, b1 in zip(ms[:-1], ms[1:]):
        cl = closed_by(tp, d[b0])
        for k in (0, 1):
            js = [j for j in cl if s[j] == k][-VAL:]
            if js:
                out[b0:b1, k] = float(np.mean(a[js]))
    return out


def ref_series(kind, rv, inp, a_src=None, abar=None):
    """Эталон видов TA/TAP/TAC (ta_run_ref с mult): a_src — часы пары j; abar — (n, 2) по дням."""
    from models_v2.s18 import ta_spec_chk as CK
    d, tp, s = np.asarray(inp["d"]), np.asarray(inp["t_plus"]), np.asarray(inp["s"], int)
    if kind == "TAC":
        # ā зависит от (состояния пары, месяца дня i): день i → строка abar[i]
        return CK.ta_run_ref(rv, inp["M"], inp["C"], s, d, tp, mult=lambda i, j: abar[i, s[j]])
    return CK.ta_run_ref(rv, inp["M"], inp["C"], s, d, tp, mult=lambda i, j: a_src[j])
