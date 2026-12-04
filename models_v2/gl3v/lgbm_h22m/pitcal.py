"""Календарь торговых дней «как известно на день d»: версии дня (торговый / нет, известно с … по …). Одно правило, без вариантов (задание В10-KALK, п. 1).

Состояние дня x года Y на день d = последняя версия с known_from ≤ d. Версии дня:
1. База. День x ≤ конца файла проекта (`torgovye_dni_moex.csv`, 30.12.2024): торговый, если он в файле; позже файла — будни Пн–Пт. База известна с `pub(Y)` = min(1 января Y, самая ранняя
   known_from фактов года Y) — дата публикации расписания года; нет фактов года — 1 января (прежнее правило проекта). Будни, которых нет в файле только из-за остановки 2022 и по которым
   в фактах только строки «остановка», в базе торговые (план «будни», остановка не была известна заранее).
2. Факты `kalendar_fakty.csv`: каждая строка — версия дня с её known_from (план → решение; повтор даты = версии во времени).
3. Умолчание ❓ «как в панели»: день, у которого календарь на конец периода расходится с датами панели (окно: от начала файла до последней даты панели), получает версию
   «как в панели» с known_from = сама дата (заранее неизвестно). Панель читается только как список дат (предикат < 2026-03-02 при чтении).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

from models_v2.gl3v.lgbm_h22m import window as W

COLS = ("date", "trading", "known_from", "known_to", "version", "source", "note")
PANEL, FILE_REL, STOP = "moex_volatility/data/features/features_all.parquet", "data/calendar/torgovye_dni_moex.csv", "остановка"


def read_facts(path: Path = W.FACTS) -> pd.DataFrame:
    """Факты: date, trading, type, known_from, source, note (строки позже границы календаря отбрасываются при чтении)."""
    f = pd.read_csv(path, parse_dates=["date", "known_from"])
    f = f[f["date"] <= W.CAL_END].rename(columns={"тип": "type", "источник": "source", "примечание": "note"})
    f["trading"] = f["торговый_да_нет"].eq("да")
    return f.drop(columns="торговый_да_нет").sort_values(["date", "known_from"], kind="stable").reset_index(drop=True)


def read_file_days(root) -> pd.DatetimeIndex:
    p = Path(root) / FILE_REL
    if not p.exists():
        raise SystemExit(f"нет входа {FILE_REL} в {root}")
    return pd.DatetimeIndex(pd.read_csv(p, parse_dates=["date"])["date"])


def read_panel_dates(root) -> pd.DatetimeIndex:
    """Список дат сессий панели (только столбец date; предикат < 2026-03-02 — при чтении). Значений RV не читается."""
    p = Path(root) / PANEL
    if not p.exists():
        raise SystemExit(f"нет входа {PANEL} в {root}")
    t = ds.dataset(p).to_table(columns=["date"], filter=ds.field("date") < W.FORBIDDEN_FROM.to_pydatetime()).to_pandas()
    return pd.DatetimeIndex(sorted(pd.to_datetime(t["date"]).unique()))


def known_from_of(row, pub: pd.Timestamp) -> pd.Timestamp:
    """Дата известности версии факта: дата его публикации (решение об остановке 2022 — день решения; выходные сессии 2025 — день объявления). Точка подмены для мутантов."""
    return row.known_from


def publication(facts: pd.DataFrame, year: int) -> pd.Timestamp:
    """pub(Y): публикация расписания года — самая ранняя дата известности фактов года, но не позже 1 января; нет фактов — 1 января."""
    jan1 = pd.Timestamp(f"{year}-01-01")
    k = facts.loc[facts["date"].dt.year == year, "known_from"]
    return min(jan1, k.min()) if len(k) else jan1


def base_version(x: pd.Timestamp, in_file: bool, file_end: pd.Timestamp, stop_plan: bool) -> tuple:
    """(торговый ли, источник базы): файл проекта — до его конца; позже — правило будних дней; остановка 2022 без прежней версии — план «будни»."""
    if x <= file_end:
        return (True, "база: файл проекта, с публикации года") if in_file else ((x.dayofweek < 5, "база: план будни (остановка 2022 не была известна)") if stop_plan else (False, "база: нет в файле"))
    return x.dayofweek < 5, "база: будни Пн–Пт (года после файла)"


def versions_of(file_days: pd.DatetimeIndex, facts: pd.DataFrame) -> pd.DataFrame:
    """Версии всех дней: date, trading, known_from, version, source, note (known_to — после схлопывания, `close`)."""
    fs, fe, inf = file_days.min(), file_days.max(), set(file_days)
    after = pd.date_range(fe + pd.Timedelta(days=1), W.CAL_END, freq="B")
    days = sorted(set(file_days) | set(facts["date"]) | set(after))
    stop_only = {d for d, g in facts.groupby("date") if (g["type"] == STOP).all()}
    pubs, rows = {}, []
    for x in days:
        pub = pubs.setdefault(x.year, publication(facts, x.year))
        t0, src0 = base_version(x, x in inf, fe, x in stop_only and x not in inf)
        rows.append((x, t0, pub, src0, ""))
        rows += [(x, bool(r.trading), known_from_of(r, pub), f"факт ({r.type})", str(r.source)[:120]) for r in facts[facts["date"] == x].itertuples()]
    v = pd.DataFrame(rows, columns=["date", "trading", "known_from", "source", "note"])
    return v[v["date"] >= fs].reset_index(drop=True)


def close(v: pd.DataFrame) -> pd.DataFrame:
    """Схлопнуть: порядок по (date, known_from), при равной известности побеждает позже записанная версия; соседние версии с тем же состоянием — одна; known_to = known_from следующей − 1 день."""
    v = v.assign(_i=range(len(v))).sort_values(["date", "known_from", "_i"], kind="stable")
    v = v.drop_duplicates(["date", "known_from"], keep="last")
    prev = v.groupby("date")["trading"].shift()
    v = v[prev.isna() | (prev != v["trading"])].copy()
    v["known_to"] = v.groupby("date")["known_from"].shift(-1) - pd.Timedelta(days=1)
    v["version"] = v.groupby("date").cumcount() + 1
    return v.drop(columns="_i")[list(COLS)].reset_index(drop=True)


def final_state(v: pd.DataFrame) -> pd.Series:
    """Состояние дня на конец периода (последняя версия): Series bool по date."""
    return v.sort_values(["date", "known_from"]).groupby("date")["trading"].last()


def vs_panel(v: pd.DataFrame, panel: pd.DatetimeIndex) -> tuple:
    """(календарь без панели, панель без календаря) в окне [начало календаря; последняя дата панели] — по состоянию на конец периода."""
    fin = final_state(v).astype(bool)
    cal = set(fin.index[fin])
    lo, hi = fin.index.min(), min(panel.max(), W.CAL_END)
    pan = {d for d in panel if lo <= d <= hi}
    return sorted(d for d in cal if lo <= d <= hi and d not in pan), sorted(pan - cal)


def default_as_panel(v: pd.DataFrame, panel: pd.DatetimeIndex) -> tuple:
    """Умолчание ❓: расхождение с панелью → версия «как в панели» с known_from = сама дата. Возвращает (новые версии, список расхождений)."""
    only_cal, only_pan = vs_panel(v, panel)
    add = [(d, False, d, "умолчание ❓: как в панели", "календарь без панели") for d in only_cal] + [(d, True, d, "умолчание ❓: как в панели", "панель без календаря") for d in only_pan]
    if not add:
        return v, only_cal, only_pan
    w = pd.concat([v.drop(columns=["known_to", "version"]), pd.DataFrame(add, columns=["date", "trading", "known_from", "source", "note"])], ignore_index=True)
    return close(w), only_cal, only_pan


def build(file_days: pd.DatetimeIndex, facts: pd.DataFrame, panel: pd.DatetimeIndex | None = None) -> tuple:
    """(версии календаря, дни «календарь без панели», дни «панель без календаря»); без панели умолчание ❓ не применяется."""
    v = close(versions_of(file_days, facts))
    return (v, [], []) if panel is None else default_as_panel(v, panel)


def write(v: pd.DataFrame, path: Path) -> None:
    out = v.copy()
    for c in ("date", "known_from", "known_to"):
        out[c] = out[c].dt.strftime("%Y-%m-%d").fillna("")
    out["trading"] = out["trading"].astype(int)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
