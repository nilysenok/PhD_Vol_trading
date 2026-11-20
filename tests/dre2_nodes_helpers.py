"""Тестировщик E3T (Ж-301): помощники для `tests/test_dre2_nodes*.py` (узлы Z1–Z7, `dre2_nodes.nodes_at`). Тестов здесь нет.

Сети нет; цены дней > 2026-11-10 не читаются; боевые `data/dre_fwd/*` не создаются (каталог `nodes/` — tmp).
- `nodes(cut, src, mod, nodes_dir)` — `mod.nodes_at` на срезе архива (`arch_end_d` = предыдущий торговый день, строки `nodes/*` не нужны), `build_k23` мемоизирован
  (ключ: cut, источник, даты, t⁺; результат — копия): 22 с вместо каждого прогона. Мемоизация не меняет результат замороженной функции.
- `clean(cut)` — эталонный прогон боевого модуля на чистом источнике (кэш процесса).
- `eq` — точное равенство Nodes (кадры, массивы, вложенные dict); `close` — ≤ 1e-12 отн. (узлы torch / XGBoost / LightGBM, Ж-248).
- `caught(check, modname, edits, tag)` — проверка проходит на боевом модуле и падает (любое исключение) на мутанте; копии — в `DRE2_MUT_DIR` (scratchpad e3t).
"""
import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)

import contextlib
import functools
import importlib
import os
import tempfile
from unittest import mock

import numpy as np
import pandas as pd

import dre2_helpers as H
from dre2_helpers import ROOT, mutant

SCRATCH = "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/e3t"
os.environ.setdefault("DRE2_MUT_DIR", SCRATCH)

from models_v2.s17 import fwd_cfg8 as F8, fwd_k1, fwd_k23 as K23, fwd_src as FSR, fwd_store as FS  # noqa: E402
from models_v2.s19 import dre2_cal as CAL, dre2_io as IO, dre2_nodes as ND  # noqa: E402
from models_v2.s19.dre2_src import Src2  # noqa: E402

M = ND.M
X1_FILES = (ROOT / "data/regen/harj_deep/E1/x1.parquet", M / "new/x1.parquet")
# cut -> предыдущий торговый день (arch_end_d): строки d < cut берутся из сохранённых файлов, `nodes/*` не нужны
CUTS = {"2026-10-15": "2026-10-14", "2026-11-02": "2026-10-30", "2026-11-06": "2026-11-05", "2026-11-10": "2026-11-09"}
CUT_ROW_ALL = ("2026-10-15", "2026-11-02", "2026-11-06")   # на этих cut в сохранённых k23/cfg8/x1 есть строка d = cut
# быстрый набор (укладывается в хук 300 с): cut 11-06 и 11-10; полный (4 cut, мутанты, чувствительность) — DRE2_SLOW=1
FAST_CUTS = list(CUTS) if os.environ.get("DRE2_SLOW") else ["2026-11-06", "2026-11-10"]
CUT_ROW = tuple(c for c in CUT_ROW_ALL if c in FAST_CUTS)
SRC = Src2()
HOLD = [SRC]


@functools.lru_cache(None)
def pit():
    return CAL.load_pit_r3()


class Stop(Exception):
    """Счётчик вызова дорогого узла: отказ до счёта не должен до него дойти."""


_MEMO = {}


@contextlib.contextmanager
def memo_k23():
    real = K23.build_k23

    def f(cut, src, dates=None, procs=2, t_next=None):
        HOLD.append(src)   # id источника не переиспользуется
        key = (str(pd.Timestamp(cut)), id(src), tuple(str(x) for x in ([] if dates is None else dates)), str(t_next))
        if key not in _MEMO:
            _MEMO[key] = real(cut, src, dates=dates, procs=procs, t_next=t_next)
        return _MEMO[key].copy()
    K23.build_k23 = f
    try:
        yield
    finally:
        K23.build_k23 = real


def nodes(cut, src=None, mod=ND, nodes_dir=None, arch_end=None, sec=None):
    nd = nodes_dir if nodes_dir is not None else tempfile.mkdtemp(prefix="dre2nd_")
    with memo_k23():
        return mod.nodes_at(cut, src or SRC, pit(), nodes_dir=nd, arch_end_d=arch_end or CUTS[str(pd.Timestamp(cut).date())], **({} if sec is None else {"sec": sec}))


@functools.lru_cache(None)
def clean(cut):
    return nodes(cut)


def saved(name):
    return pd.concat([pd.read_parquet(p) for p in ND.SAVED[name]], ignore_index=True)


def saved_k1():
    return pd.concat([pd.read_parquet(M / "k1.parquet"), pd.read_parquet(M / "new/k1.parquet")], ignore_index=True)


def saved_x1():
    return pd.concat([pd.read_parquet(p) for p in X1_FILES], ignore_index=True)


def arr_eq(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind in "fc":
        return bool(np.array_equal(a, b, equal_nan=True))
    if a.dtype.kind == "M":
        return bool(np.array_equal(a.view("i8"), b.view("i8")))
    return bool(np.array_equal(a, b))


def eq(a, b) -> bool:
    """Точное равенство (кадры: столбцы, dtype, значения; массивы; dict; поля dataclass)."""
    if isinstance(a, pd.DataFrame):
        return isinstance(b, pd.DataFrame) and list(a.columns) == list(b.columns) and len(a) == len(b) and all(
            arr_eq(a[c].to_numpy(), b[c].to_numpy()) for c in a.columns) and arr_eq(np.asarray(a.index), np.asarray(b.index))
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)
    if hasattr(a, "__dataclass_fields__"):
        return all(eq(getattr(a, f), getattr(b, f)) for f in a.__dataclass_fields__)
    if isinstance(a, (np.ndarray, pd.Index)):
        return arr_eq(a, b)
    return bool(a == b) or (a is pd.NaT and b is pd.NaT)


def diff_fields(a, b) -> list:
    return [f for f in a.__dataclass_fields__ if not eq(getattr(a, f), getattr(b, f))]


def close(got: pd.DataFrame, ref: pd.DataFrame, tol=1e-12, cols=None) -> bool:
    """Столбцы и dtype те же; float — относительное расхождение ≤ tol (NaN = NaN), остальное точно."""
    got, ref = got.reset_index(drop=True), ref.reset_index(drop=True)
    cols = list(ref.columns) if cols is None else cols
    if list(got[cols].columns) != list(ref[cols].columns) or len(got) != len(ref) or ([d.kind for d in got[cols].dtypes] != [d.kind for d in ref[cols].dtypes]):
        return False
    for c in cols:
        a, b = got[c].to_numpy(), ref[c].to_numpy()
        if a.dtype.kind == "M":      # разрешение времени (ns / ms) — не значение; dtype проверяется отдельно (`dtype_diff`)
            a, b = a.astype("datetime64[ns]"), b.astype("datetime64[ns]")
        ok = bool(np.allclose(a, b, rtol=tol, atol=1e-300, equal_nan=True)) if a.dtype.kind == "f" else arr_eq(a, b)
        if not ok:
            return False
    return True


def dtype_diff(df: pd.DataFrame, ref: pd.DataFrame) -> dict:
    return {c: (str(df[c].dtype), str(ref[c].dtype)) for c in ref.columns if df[c].dtype != ref[c].dtype}


def counters(names=("daily", "store", "k23", "cfg8")):
    """Подмена дорогих узлов счётчиком: вызов фиксируется и поднимает Stop. -> (список вызовов, список patch)."""
    calls, target = [], dict(daily=(fwd_k1, "build_daily_sber"), store=(FS, "build_store"), k23=(K23, "build_k23"), cfg8=(F8, "build_cfg8"))
    ps = []
    for n in names:
        def f(*a, _n=n, **k):
            calls.append(_n)
            raise Stop(_n)
        ps.append(mock.patch.object(target[n][0], target[n][1], f))
    return calls, ps


@contextlib.contextmanager
def patched(ps):
    with contextlib.ExitStack() as st:
        for p in ps:
            st.enter_context(p)
        yield


def refused(fn, *a, **k):
    """Вызов обязан дать `IO.Refusal` (Stop или иной сбой — это «дошло до счёта» / не тот отказ)."""
    try:
        fn(*a, **k)
    except IO.Refusal as e:
        return str(e)
    except Exception as e:
        raise AssertionError("ожидался Refusal, получено %s: %s" % (type(e).__name__, str(e)[:120])) from None
    raise AssertionError("ожидался Refusal")


def caught(check, modname, edits, tag):
    """check(mod) проходит на боевом модуле и падает (любое исключение) на мутанте."""
    check(importlib.import_module("models_v2.s19." + modname))
    with mutant(modname, edits, tag) as m:
        try:
            check(m)
        except (Exception, SystemExit):     # `IO.Refusal` наследует SystemExit
            return
    raise AssertionError("мутант %s/%s не пойман" % (modname, tag))


class Corrupt(Src2):
    """Порча всех баров с begin > ref (до обрезки по cut): цены/объём меняются, begin нет."""

    def __init__(self, ref):
        super().__init__()
        self.ref = pd.Timestamp(ref)

    def _read(self, path, limit, columns=None):
        df = pd.read_parquet(path, columns=columns)
        if columns is None:
            m = df["begin"] > self.ref
            for c in ("open", "high", "low", "close", "value"):
                if c in df.columns:
                    df.loc[m, c] = df.loc[m, c] * 1.37 + 3.0
            if "volume" in df.columns:
                df.loc[m, "volume"] = (df.loc[m, "volume"] * 3 + 7).astype("int64")
        return df[df["begin"] <= limit].reset_index(drop=True)


@functools.lru_cache(None)
def corrupt_src(cut, minutes=0):
    """Порча после d 18:40 (minutes = 0) или раньше на `minutes` (чувствительность: 18:30 → портится легальный бар 18:40). Один объект на (cut, minutes): ключ мемо."""
    s = Corrupt(pd.Timestamp(cut) + pd.Timedelta(hours=18, minutes=40) - pd.Timedelta(minutes=minutes))
    HOLD.append(s)
    return s


@functools.lru_cache(None)
def corrupt_nodes(cut, minutes=0):
    return nodes(cut, src=corrupt_src(cut, minutes))


def freeze_file(tmp_path, packages):
    import json
    p = tmp_path / "FREEZE_v2.json"
    p.write_text(json.dumps({"packages": packages}), encoding="utf-8")
    return p


def nodes_dir_rows(nd, days_k23, days_cfg8, arch_end="2026-11-04"):
    """`nodes/*` как у бегуна (шаг 16): строки сохранённых k23 / cfg8 без rv (tmp)."""
    nd.mkdir(parents=True, exist_ok=True)
    for name, days in (("k23", days_k23), ("cfg8", days_cfg8)):
        ref = saved(name)
        rows = ref[ref[ND.KEY[name]].isin(pd.to_datetime(list(days)))].drop(columns="rv")
        if len(rows):
            rows.to_parquet(nd / f"{name}.parquet", index=False)
    return nd


__all__ = ["H", "ROOT"]
