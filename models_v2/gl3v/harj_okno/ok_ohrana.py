"""HARJ-OKNO: охрана отложенной выборки. (1) Любая дата прогноза или цели позже 03.02.2026 — `HeldOutError` (функции `harj_gl3.g3_ohrana`); (2) `data/fwd*`, `OTL`, `test_locked/`, `.env` не открываются:
хук аудита Python на `open` и обёртка `pandas.read_parquet`/`read_csv` (parquet читается нативно, без события `open`) пишут все пути; `report()` называет запрещённые. (3) В выходах нет дат позже 03.02.2026 (ISO и ДД.ММ.ГГГГ)."""
from __future__ import annotations

import os
import re
import sys
from unittest import mock

import pandas as pd

from models_v2.gl3v.harj_gl3 import g3_ohrana as O

from . import ok_spec as S

HeldOutError = O.HeldOutError
FORBID = re.compile(r"(^|/)(data/fwd[^/]*|OTL[^/]*|test_locked|\.env[^/]*)(/|$)")
ISO, DMY = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), re.compile(r"\b(\d{2})\.(\d{2})\.(\d{4})\b")
OPENED: list = []
_STATE = {"hook": False, "on": False}


def _hook(event: str, args: tuple) -> None:
    if _STATE["on"] and event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        OPENED.append(os.fsdecode(args[0]))


def start() -> None:
    """Включает запись открываемых путей (хук ставится один раз на процесс)."""
    if not _STATE["hook"]:
        sys.addaudithook(_hook)
        _STATE["hook"] = True
    OPENED.clear()
    _STATE["on"] = True


def stop() -> None:
    _STATE["on"] = False


def logged(fn, name: str):
    def wrap(path, *a, **kw):
        if _STATE["on"]:
            OPENED.append(str(path))
        return fn(path, *a, **kw)
    wrap.__name__ = name
    return wrap


def patches():
    """Контекст: pandas.read_parquet/read_csv пишут путь в OPENED."""
    stack = mock.patch.multiple(pd, read_parquet=logged(pd.read_parquet, "read_parquet"), read_csv=logged(pd.read_csv, "read_csv"))
    return stack


def report() -> dict:
    bad = sorted({p for p in OPENED if FORBID.search(p.replace("\\", "/"))})
    return {"n_opened": len(OPENED), "n_forbidden": len(bad), "forbidden": bad}


def assert_frame(fr: pd.DataFrame, what: str) -> None:
    O.assert_limit(fr["date"], f"{what}: дата прогноза")
    if "tp" in fr.columns:
        O.assert_limit(fr["tp"], f"{what}: дата цели")


def late_dates(text: str) -> list:
    """Даты в тексте (ISO и ДД.ММ.ГГГГ) позже 03.02.2026."""
    found = [pd.Timestamp(int(y), int(m), int(d)) for y, m, d in ISO.findall(text) if 1 <= int(m) <= 12 and 1 <= int(d) <= 31]
    found += [pd.Timestamp(int(y), int(m), int(d)) for d, m, y in DMY.findall(text) if 1 <= int(m) <= 12 and 1 <= int(d) <= 31]
    return sorted({str(x.date()) for x in found if x > S.LIMIT})


def scan_outputs() -> dict:
    """{файл: даты позже 03.02.2026}: тексты выходов и столбцы дат рядов; пусто — ok."""
    bad = {}
    for p in sorted(S.DOCS.glob("OKNO*")) + sorted(S.DOCS.glob("SCHET_OKNO.json")):
        late = late_dates(p.read_text(encoding="utf-8"))
        if late:
            bad[p.name] = late
    for p in sorted(S.OUT.glob("*.parquet")):
        d = pd.read_parquet(p, columns=["date", "tp"])
        late = [c for c in ("date", "tp") if pd.to_datetime(d[c]).max() > S.LIMIT]
        if late:
            bad[p.name] = late
    return bad
