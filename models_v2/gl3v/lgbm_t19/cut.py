"""Границы листа В9-T19 / В10-T19b и чтение с предикатом по дате ПРИ чтении: ни одна строка признаков с датой > 2019-12-30 в память не попадает.

LIMIT — первая запрещённая дата (чтение `date < 2019-12-31`), LAST — последний разрешённый день, D_STAR — последний день валидации 2018 (параметры слоёв замораживаются на нём).
`source` — контекст `lgbm_h1f.access.source` с границей LIMIT (панель, матрица признаков `common.data`); `read_dated` — parquet с предикатом pyarrow; `check_max` — отказ в коде.

В10-T19b: строки теста — все пары с датой d в 2019 году (4 284). RV панели в (LAST; TARGET_LAST] читается ТОЛЬКО как цель этих строк (`read_target_ext`: столбцы date, ticker, rv; предикат при чтении):
`add_targets_ext` дописывает эти строки к панели на время расчёта y / yc / tp и УДАЛЯЕТ — в панели, признаках, якорях и рыночных рядах дат позже LAST нет (`check_panel`); отказ на цели позже TARGET_LAST (`check_pairs`).
"""
from __future__ import annotations

import contextlib
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1f import access

EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")  # входы только чтением (--data-root)
LAST = pd.Timestamp("2019-12-30")
LIMIT = LAST + pd.Timedelta(days=1)
TARGET_LAST = pd.Timestamp("2020-02-10")  # последняя дата RV панели, разрешённая как цель строк 2019 года
TARGET_LIMIT = TARGET_LAST + pd.Timedelta(days=1)
N_TEST = 4284  # 252 сессии × 17 бумаг: строк теста на каждом горизонте (ITOG_2019.csv)
D_STAR = pd.Timestamp("2018-12-31")  # конец валидации 2018: пары с t⁺ ≤ D_STAR оценивают параметры, потом заморозка
Y_TEST = 2019
SEEDS = (42, 43, 44)
THREADS = 3  # num_threads ≤ 3
TARGET_COLS = ["date", "ticker", "rv"]


class CutError(RuntimeError):
    """В памяти строка с датой позже 2019-12-30 (или цель позже 2020-02-10)."""


def check_max(df: pd.DataFrame, cols=("date",), what: str = "") -> None:
    """Отказ, если в кадре есть дата позже LAST (проверяются столбцы `cols`, пустые значения пропускаются)."""
    for c in cols:
        if c in df.columns and len(df) and pd.to_datetime(df[c]).max() > LAST:
            raise CutError(f"{what or 'кадр'}: {c} = {pd.to_datetime(df[c]).max().date()} > {LAST.date()}")


def check_target(df: pd.DataFrame, cols=("date",), what: str = "") -> None:
    """Отказ, если в кадре есть дата позже TARGET_LAST (граница цели строк 2019 года)."""
    for c in cols:
        if c in df.columns and len(df) and pd.to_datetime(df[c]).max() > TARGET_LAST:
            raise CutError(f"{what or 'кадр'}: {c} = {pd.to_datetime(df[c]).max().date()} > {TARGET_LAST.date()}")


def check_panel(panel: pd.DataFrame, what: str = "панель") -> None:
    """В панели (признаки, якоря, рыночные ряды) дат позже LAST нет: строки цели удалены после расчёта y / tp."""
    check_max(panel, ("date",), what)


def check_pairs(pr: pd.DataFrame, what: str = "пары") -> None:
    """Пары (date, tp): строка не позже LAST; t⁺ не позже TARGET_LAST; t⁺ позже LAST — только у строк года теста (цель читается лишь для них)."""
    check_max(pr, ("date",), what)
    check_target(pr, ("tp",), what)
    late = pd.to_datetime(pr["tp"]) > LAST
    if late.any() and (pd.to_datetime(pr.loc[late, "date"]).dt.year != Y_TEST).any():
        raise CutError(f"{what}: t⁺ позже {LAST.date()} у строки не года {Y_TEST}")


def check_n_test(pr: pd.DataFrame, what: str = "пары") -> None:
    """Строк теста (дата d в 2019 году) ровно N_TEST = 4 284 (252 сессии × 17 бумаг); иначе — отказ (цель обрезана или лишние строки)."""
    n = int((pd.to_datetime(pr["date"]).dt.year == Y_TEST).sum())
    if n != N_TEST:
        raise CutError(f"{what}: строк теста {n} ≠ {N_TEST}")


def reads_problems(log: list) -> list:
    """Журнал чтений (записи `read_dated` / `calendar` / бары / `access.source` / `read_target_ext`): граница позже LIMIT или максимальная дата позже LAST — нарушение.

    Запись с `target_only` (чтение цели): допустимы граница TARGET_LIMIT, max_date ≤ TARGET_LAST и ровно столбцы date, ticker, rv.
    """
    bad = []
    for r in log:
        if isinstance(r, (tuple, list)):
            if pd.Timestamp(r[1]) > LIMIT:
                bad.append(f"{r[0]}: граница {r[1]} позже {LIMIT.date()}")
            continue
        if r.get("target_only"):
            if pd.Timestamp(r["until"]) > TARGET_LIMIT or (r.get("max_date") and pd.Timestamp(r["max_date"]) > TARGET_LAST) or list(r.get("columns", [])) != TARGET_COLS:
                bad.append(f"{r.get('file')}: чтение цели вне границы {TARGET_LAST.date()} или не только date/ticker/rv")
            continue
        if r.get("until") and pd.Timestamp(r["until"]) > LIMIT:
            bad.append(f"{r.get('file')}: граница {r['until']}")
        if r.get("max_date") and pd.Timestamp(r["max_date"]) > LAST:
            bad.append(f"{r.get('file')}: max_date {r['max_date']}")
        if r.get("max_begin") and r["max_begin"] != "NaT" and pd.Timestamp(r["max_begin"]) >= LIMIT:
            bad.append(f"{r.get('file')}: max_begin {r['max_begin']}")
    return bad


def read_target_ext(path, log: list | None = None) -> pd.DataFrame:
    """RV строк панели в (LAST; TARGET_LAST], 17 бумаг: столбцы date, ticker, rv; предикат pyarrow ПРИ чтении. Используется только как цель строк 2019 года."""
    p = Path(path)
    t = pq.read_table(p, columns=TARGET_COLS, filters=[("date", ">", access.bound(p, LAST)), ("date", "<", access.bound(p, TARGET_LIMIT))]).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    t = t[t["ticker"].isin(data.TICKERS)].reset_index(drop=True)
    check_target(t, ("date",), str(p))
    if len(t) and (pd.to_datetime(t["date"]).min() <= LAST or t.duplicated(["date", "ticker"]).any()):
        raise CutError(f"{p}: строки цели не в (LAST; TARGET_LAST] или дубль ключа")
    if log is not None:
        log.append({"file": str(p), "until": str(TARGET_LIMIT.date()), "target_only": True, "columns": TARGET_COLS, "rows": len(t), "max_date": str(t["date"].max().date()) if len(t) else None})
    return t


def add_targets_ext(g: pd.DataFrame, ext_rows: pd.DataFrame, orig) -> pd.DataFrame:
    """Панель `g` (date ≤ LAST, по (ticker, date)) → то же с целями из строк `ext_rows`: `orig` (`data._add_targets`) считается на панели + строки цели, затем строки цели удаляются.

    Окна rv_d0 / rv_w0 / rv_m0 — назад (строки до LAST не меняются); y{h}, yc{h}, tp{h} у последних h сессий бумаги берутся из строк цели.
    """
    check_max(g, ("date",), "панель до расчёта целей")
    e = ext_rows[ext_rows["ticker"].isin(g["ticker"].unique())]
    big = pd.concat([g, e], ignore_index=True).sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    out = orig(big)
    out = out[out["date"] <= LAST].reset_index(drop=True)
    if len(out) != len(g) or not (out["date"].to_numpy() == g["date"].to_numpy()).all() or not (out["ticker"].to_numpy() == g["ticker"].to_numpy()).all():
        raise CutError("панель после расчёта целей не совпала с панелью до него")
    check_panel(out)
    check_target(out, [c for c in out.columns if c.startswith("tp")], "цели панели")
    return out


@contextlib.contextmanager
def source(ext: Path = EXT, target: bool = True):
    """Контекст чтения входов `common.data` (features_all, features_pit_v3) с предикатом `date < LIMIT`; выход — прокладка с журналом `calls`.

    target=True: на время контекста `data._add_targets` дописывает цели из `read_target_ext` (строки 2019 года получают цель в пределах TARGET_LAST); запись о чтении цели — в `calls`.
    """
    with access.source(Path(ext), LIMIT) as sh:
        orig = data._add_targets
        if target:
            rows = read_target_ext(data.FEATURES_DISS, sh.calls)
            data._add_targets = lambda g: add_targets_ext(g, rows, orig)
        try:
            yield sh
        finally:
            data._add_targets = orig


def read_dated(path, columns: list, until: pd.Timestamp = LIMIT, log: list | None = None) -> pd.DataFrame:
    """parquet со строками `date < until` (предикат pyarrow при чтении); `until` не позже LIMIT, иначе отказ."""
    if until > LIMIT:
        raise CutError(f"граница чтения {until.date()} позже {LIMIT.date()}")
    t = ds.dataset(Path(path)).to_table(columns=columns, filter=ds.field("date") < until.to_pydatetime()).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    check_max(t, ("date",), str(path))
    if log is not None:
        log.append({"file": str(path), "until": str(until.date()), "rows": len(t), "max_date": str(t["date"].max().date()) if len(t) else None})
    return t
