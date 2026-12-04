"""Лист H22, дополнение к П8 (04.12 (круг 2), записано после счёта, на вердикт по правилам не влияет): определение цели h22 и следствие для даты 24.02.2022.

Цель h22 — RV одного дня t+22 (`y22 = rv.shift(-22)` в панели), а не среднее RV за 22 дня (`yc22`): шок одного дня попадает ровно в одну дату прогноза каждой бумаги.
Строки окна — как в П8 (`h22_dates.row_contrib`, вклад строки в М17); дата цели t⁺ строки — дата строки той же бумаги через h позиций (как `h22_dates.target_dates`).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from ..common import data
from . import h22_data as D
from . import h22_dates as X
from . import spec_series as SS

DAY = pd.Timestamp("2022-02-24")
WINDOW = (pd.Timestamp("2022-02-24"), pd.Timestamp("2022-03-05"))
STATUS = "дополнение 04.12 (круг 2), записано после счёта, на вердикт по правилам не влияет"
DATA_PY = Path(__file__).resolve().parents[1] / "common/data.py"
TARGET_RX = re.compile(r'g\[f"y\{h\}"\]\s*=\s*by\["rv"\]\.shift\(-h\)')
DOC_RX = re.compile(r"цели y\{h\} \(RV дня t\+h\)")


def _find(lines: list, rx) -> int:
    """Номер (с 1) первой строки с выражением; нет — ошибка (определение сменилось, документ не писать)."""
    for i, s in enumerate(lines, 1):
        if rx.search(s):
            return i
    raise ValueError(f"{DATA_PY}: не найдено {rx.pattern}")


def target_line() -> tuple:
    """(путь от корня проекта, номер строки кода, текст строки кода, номер строки описания) определения цели `y{h}` в `common/data.py`."""
    lines = DATA_PY.read_text(encoding="utf-8").splitlines()
    n = _find(lines, TARGET_RX)
    return f"models_v2/gl3v/common/{DATA_PY.name}", n, lines[n - 1].strip(), _find(lines, DOC_RX)


def load_panel() -> pd.DataFrame:
    """Панель диссертации (date, ticker, rv) по 17 бумагам, строки с датой прогноза после 31.12.2025 не читаются (фильтр при чтении parquet)."""
    P = pd.read_parquet(SS.FEATURES, columns=["date", "ticker", "rv"], filters=[("date", "<=", SS.LAST_DATE)])
    P["date"] = pd.to_datetime(P["date"])
    return P[P["ticker"].isin(data.TICKERS)].reset_index(drop=True)


def target_check(frame: pd.DataFrame, panel: pd.DataFrame, h: int = D.H) -> dict:
    """Что стоит в цели ряда: строк с известной целью в панели, совпавших побитно с RV дня t+h (`rv.shift(-h)`) и с средним RV за h следующих дней (`rolling(h).mean().shift(-h)`)."""
    P = panel.sort_values(["ticker", "date"]).reset_index(drop=True)
    by = P.groupby("ticker", sort=False)["rv"]
    P["y"], P["yc"] = by.shift(-h), by.transform(lambda s: s.rolling(h).mean().shift(-h))
    m = frame.merge(P[["date", "ticker", "y", "yc"]], on=["date", "ticker"], how="inner")
    ok = m["y"].notna()
    return {"n_compared": int(ok.sum()), "n_equal_y": int((m.loc[ok, "rv"] == m.loc[ok, "y"]).sum()), "n_equal_yc": int((m.loc[ok, "rv"] == m.loc[ok, "yc"]).sum())}


def row_targets(L: pd.DataFrame, frame: pd.DataFrame, h: int = D.H) -> pd.DataFrame:
    """Строки окна с вкладом `c` в М17 и датой цели `tplus` (дата строки той же бумаги через h позиций кадра ряда; у последних h строк бумаги — NaT)."""
    f = frame.sort_values(["ticker", "date"])
    tp = f.assign(tplus=f.groupby("ticker")["date"].shift(-h))[["date", "ticker", "tplus"]]
    return X.row_contrib(L).merge(tp, on=["date", "ticker"], how="left")


def target_in(r: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.Series:
    """Строки с датой цели в [lo; hi] (границы включительно)."""
    return (r["tplus"] >= lo) & (r["tplus"] <= hi)


def covers(r: pd.DataFrame, day: pd.Timestamp) -> pd.Series:
    """Строки, у которых интервал (d, t⁺] содержит `day`: d < day ≤ t⁺ (правая граница включена: день цели накрывается)."""
    return (r["date"] < day) & (r["tplus"] >= day)


def part(r: pd.DataFrame, mask: pd.Series) -> dict:
    """Дат, строк и доля М17 (сумма вкладов строк маски / сумма вкладов всех строк = М17 окна)."""
    return {"n_dates": int(r.loc[mask, "date"].nunique()), "n_rows": int(mask.sum()), "share": float(r.loc[mask, "c"].sum() / r["c"].sum())}


def build(L: pd.DataFrame, frame: pd.DataFrame, panel: pd.DataFrame, h: int = D.H) -> pd.DataFrame:
    """P8_CELI: определение цели (путь:строка кода) и сверка цели ряда с панелью, даты с t⁺ в 24.02–05.03.2022, даты, накрывающие 24.02.2022, разбор по дате с наибольшим вкладом."""
    path, line, text, doc = target_line()
    chk, r = target_check(frame, panel, h), row_targets(L, frame, h)
    top = X.by_date(L).index[0]
    a, b = part(r, target_in(r, *WINDOW)), part(r, covers(r, DAY))
    b_top, b_rest = part(r, covers(r, DAY) & (r["date"] == top)), part(r, covers(r, DAY) & (r["date"] != top))
    dates = ";".join(d.date().isoformat() for d in sorted(r.loc[target_in(r, *WINDOW), "date"].unique()))
    rows = [("target_definition", text, f"{path}:{line} (описание: {path}:{doc}); y{{h}} — RV дня t+h; среднее RV за h дней — yc{{h}} (строка {line + 1}), в цель не входит"),
            ("target_check_compared", chk["n_compared"], "строк ряда L6 с известной целью в панели (дата прогноза ≤ 2025; у последних h строк бумаги цель позже)"),
            ("target_check_equal_y", chk["n_equal_y"], "совпало побитно с RV дня t+h (rv.shift(-h))"), ("target_check_equal_yc", chk["n_equal_yc"], "совпало побитно со средним RV за h следующих дней"),
            ("target_in_window_dates", a["n_dates"], f"даты прогноза с t⁺ в {WINDOW[0].date()} … {WINDOW[1].date()}: {dates}"), ("target_in_window_rows", a["n_rows"], "строк (дата × бумага)"),
            ("target_in_window_share", a["share"], "доля М17"),
            ("covers_dates", b["n_dates"], f"даты, у которых (d, t⁺] содержит {DAY.date()}: d < {DAY.date()} ≤ t⁺"), ("covers_rows", b["n_rows"], "строк (дата × бумага)"),
            ("covers_share", b["share"], "доля М17"),
            ("covers_top_date", top.date().isoformat(), "дата с наибольшим вкладом (П8)"), ("covers_top_share", b_top["share"], "доля М17: эта дата"),
            ("covers_rest_dates", b_rest["n_dates"], "остальные накрывающие даты"), ("covers_rest_share", b_rest["share"], "доля М17: остальные накрывающие даты")]
    return pd.DataFrame(rows, columns=["item", "value", "note"]).assign(status=STATUS)
