"""HARJ-CENTR: охрана отложенной выборки — отказ ДО счёта. (1) Панель, идущая в счёт: дата прогноза или цель (`tp{h}`) позже 03.02.2026 — `HeldOutError` (функции `harj_gl3.g3_ohrana`). (2) Путь с `data/fwd*`, `OTL`,
`test_locked`, `.env` — `PathError` до чтения. (3) Аудит открытий: хук Python на `open` и обёртка `pandas.read_parquet/read_csv` пишут все пути; `report()` называет запрещённые."""
from __future__ import annotations

import os
import re
import sys
from unittest import mock

import pandas as pd

from models_v2.gl3v.harj_gl3 import g3_ohrana as O

from . import ct_spec as S

HeldOutError = O.HeldOutError
FORBID = re.compile(r"(^|/)(data/fwd[^/]*|OTL[^/]*|test_locked|\.env[^/]*)(/|$)")
OPENED: list = []
_STATE = {"hook": False, "on": False}


class PathError(Exception):
    """Открывается путь отложенной выборки (`data/fwd*`, `OTL`, `test_locked`, `.env`)."""


def check_path(path) -> str:
    p = str(path).replace("\\", "/")
    if FORBID.search(p):
        raise PathError(f"путь {p}: отложенная выборка и секреты не открываются")
    return p


def guard_panel(p: pd.DataFrame, limit: pd.Timestamp = None) -> None:
    """Все даты прогноза и цели панели не позже 03.02.2026; иначе HeldOutError — до первого вычисления."""
    lim = S.LIMIT if limit is None else limit
    O.assert_limit(p["date"], "панель: дата прогноза", lim)
    for h in S.HORIZONS:
        O.assert_limit(p[f"tp{h}"], f"панель: дата цели h{h}", lim)


def guard_frame(fr: pd.DataFrame, what: str) -> None:
    O.assert_limit(fr["date"], f"{what}: дата прогноза")
    O.assert_limit(fr["tp"], f"{what}: дата цели")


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


def _logged(fn):
    def wrap(path, *a, **kw):
        if _STATE["on"]:
            OPENED.append(str(path))
        return fn(path, *a, **kw)
    return wrap


def patches():
    """Контекст: pandas.read_parquet/read_csv пишут путь в OPENED (parquet читается нативно, без события `open`)."""
    return mock.patch.multiple(pd, read_parquet=_logged(pd.read_parquet), read_csv=_logged(pd.read_csv))


def report() -> dict:
    bad = sorted({p for p in OPENED if FORBID.search(p.replace("\\", "/"))})
    return {"n_opened": len(OPENED), "n_forbidden": len(bad), "forbidden": bad}
