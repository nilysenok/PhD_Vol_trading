"""Загрузка окна (dev или full) для ансамбля F3 × MON и S4: панель и ряд F3 — функции `lgbm_h22f.frame` без изменений; здесь — ряд MON (три зерна),
календарь (потоковый фильтр даты при чтении) и среда слоёв `FullEnv` (методы `lgbm_h22c.env.Env` без правки, своя загрузка вместо `Env.__init__`).

Фильтр дат — при чтении: parquet — предикат pyarrow, CSV календаря — построчно, строка с датой ≥ границы в таблицу не попадает.
"""
from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from models_v2.gl3v.lgbm_h22a import stages
from models_v2.gl3v.lgbm_h22a.load import SEEDS
from models_v2.gl3v.lgbm_h22c import cal, market, sloi as L
from models_v2.gl3v.lgbm_h22c.env import Env
from models_v2.gl3v.lgbm_h22f import frame as F
from models_v2.gl3v.lgbm_h22g import window as W

BAN = ("fwd", "OTL", "PROTOKOL_OTLOZH")


def date_limit(win) -> tuple:
    """(граница, строгая ли): dev — дата ≤ 31.12.2021; full — дата < 2026-03-02 (читается в момент вызова)."""
    return (W.CUT_DEV, False) if win.name == "dev" else (W.FORBIDDEN_FROM, True)


def file_sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_mon_sha(root, win) -> None:
    """Full: sha256 файлов MON по байтам обязан совпасть с записанным в `window.py` — до чтения строк. Dev: не проверяется (файлы листа H22C)."""
    if win.name != "full":
        return
    for s in SEEDS:
        p = Path(root) / W.mon_rel(win, s)
        if not p.exists():
            raise SystemExit(f"нет ряда MON full: {p.name}")
        if (got := file_sha(p)) != W.MON_FULL_SHA[s]:
            raise SystemExit(f"отказ: sha256 {p.name} {got} ≠ записанному {W.MON_FULL_SHA[s]}; строки не читались")


def read_mon_seed(root, win, seed: int, log: list | None = None) -> pd.Series:
    """f зерна MON по ключу (date, ticker); предикат даты — при чтении. Только пути `mon_rel` своего окна."""
    rel = W.mon_rel(win, seed)
    if any(b in rel for b in BAN):
        raise SystemExit(f"отказ: запрещённый вход {rel}")
    p = Path(root) / rel
    if not p.exists():
        raise SystemExit(f"нет входа {rel} в {root}")
    lim, strict = date_limit(win)
    col = ds.field("date")
    t = ds.dataset(p).to_table(columns=["date", "ticker", "f"], filter=(col < lim.to_pydatetime()) if strict else (col <= lim.to_pydatetime())).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    if log is not None:
        log.append({"file": rel, "размер": p.stat().st_size, "строк": len(t)})
    return t.set_index(["date", "ticker"])["f"]


def add_mon(D: pd.DataFrame, root, win, log: list | None = None) -> pd.DataFrame:
    """Столбцы m42…m44 и mon на ключах кадра — теми же операциями, что `lgbm_h22a.load` (exp среднего ln по одному ряду; затем по трём зёрнам)."""
    idx = pd.MultiIndex.from_frame(D[["date", "ticker"]])
    D = D.copy()
    for s in SEEDS:
        v = read_mon_seed(root, win, s, log).reindex(idx).to_numpy()
        lf = np.mean([np.log(v)], axis=0)
        if not np.isfinite(lf).all():
            raise SystemExit("отказ: ключи ряда MON не совпали с рядом F3")
        D[f"m{s}"] = np.exp(lf)
    D["mon"] = np.exp(np.mean([np.log(D[f"m{s}"]) for s in SEEDS], axis=0))
    return D


def _read_csv_until(p: Path, lim: pd.Timestamp, strict: bool, **kw) -> pd.DataFrame:
    """CSV с датой в первом столбце: строки с датой за границей отбрасываются при чтении (в таблицу не попадают)."""
    keep = []
    with open(p, encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        keep.append(next(rd))
        for row in rd:
            d = pd.Timestamp(row[0])
            if d < lim if strict else d <= lim:
                keep.append(row)
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(keep)
    return pd.read_csv(io.StringIO(buf.getvalue()), **kw)


def read_calendar(root, win, log: list | None = None) -> tuple:
    """(дни торгов [date, known_from], экспирации [date, known_from, known_to]) — как `lgbm_h22c.cal.read_calendar`, но граница даты — окна (dev ≤ 31.12.2021; full < 2026-03-02)."""
    lim, strict = date_limit(win)
    paths = []
    for rel in (W.CAL_DAYS, W.CAL_EXPS):
        p = Path(root) / rel
        if any(b in rel for b in BAN) or not p.exists():
            raise SystemExit(f"нет входа {rel} в {root}")
        paths.append(p)
        if log is not None:
            log.append({"file": rel, "размер": p.stat().st_size})
    d = _read_csv_until(paths[0], lim, strict, parse_dates=["date"])
    d["known_from"] = pd.to_datetime(d["date"].dt.year.astype(str) + "-01-01")
    e = _read_csv_until(paths[1], lim, strict, parse_dates=["date", "known_from", "known_to"])
    e[["known_from", "known_to"]] = e[["known_from", "known_to"]].apply(pd.to_datetime)
    return d.reset_index(drop=True), e.reset_index(drop=True)


class FullEnv(Env):
    """Среда слоёв H22-8 / H22-9 на кадре окна. Методы `s3`, `cap`, `cal`, `layers4`, `rows_of` — `lgbm_h22c.env.Env` без правки; контроли и EQ22 не считаются."""

    def __init__(self, D: pd.DataFrame, P: pd.DataFrame, days: pd.DataFrame, exp: pd.DataFrame):
        self.log, self.D, self.C = [], D, stages.Ctx(D)
        self.pr = L.pairs(D["date"].to_numpy("datetime64[ns]"), D["tp"].to_numpy("datetime64[ns]"), D["rv"].to_numpy())
        self.X = market.market(P)
        self.dates_u = np.unique(D["date"].to_numpy("datetime64[ns]"))
        self.codes, self.k = self.C.dt.codes, self.C.dt.k
        self.days, self.exp = days, exp
        self.tcat = cal.target_cats(days, exp, self.dates_u)
        self.coef = cal.coef_by_date(cal.coef_matrix(self.X, exp, self.dates_u), self.tcat)[self.codes]
        self.coef_perm, self.eq = None, {}


def build(root, win, cand: W.Cand, log: list | None = None, P=None, F3=None) -> FullEnv:
    """Кадр окна (панель, F3, при необходимости MON), календарь окна, среда слоёв. Порядок: sha файлов MON → чтение."""
    if cand.needs_mon:
        check_mon_sha(root, win)
    P = F.read_panel(root, win, log) if P is None else P
    D = F.build(root, win, log, P, F.read_f3(root, win, log) if F3 is None else F3)
    if cand.needs_mon:
        D = add_mon(D, root, win, log)
    days, exp = read_calendar(root, win, log)
    return FullEnv(D, P, days, exp)
