"""Чтение источников сводных таблиц и правила отказа (Ж-312, разд. 10)."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

MODELS = ("GJR-GARCH", "LSTM", "GRU", "HAR-J", "XGBoost", "LightGBM", "Гибрид")  # порядок очереди закрытия (блок, п. 2)
HS = (1, 5, 22)
STATUSES = (
    "ожидает запуска", "выполняется расчёт", "результат получен", "проводится проверка",
    "таргет достигнут", "проводится упрощение", "горизонт завершён", "модель завершена",
)
NEED_RESULT = STATUSES[2:]  # статус «есть результат» без текущего ряда в M17_ALL — отказ
STREAMS = ("вычислительный", "исследовательский")
DASH = "—"
# какой ряд M17_ALL.csv — «текущий результат» модели (full, М17 и D1)
CURRENT = {"GJR-GARCH": "gjr", "LSTM": "lstm", "GRU": "gru", "HAR-J": "t1_final", "XGBoost": "t2",
           "LightGBM": "t3", "Гибрид": "t4_f"}
# печатное число диссертации: подпись окна и ряд M17_ALL.csv, по которому оно сверяется (D1, 3 знака)
PRINTED = {"GJR-GARCH": ("тест 2019", "gjr_t19"), "LSTM": ("тест 2019", "lstm_t19"), "GRU": ("тест 2019", "gru_t19"),
           "HAR-J": ("full D1", "har_pr"), "XGBoost": ("full D1", "xgb_pr"), "LightGBM": ("full D1", "lgb_pr"),
           "Гибрид": ("full D1", "hyb_pr")}
WINDOW = {"full D1": "full", "тест 2019": "test2019"}
HEADS = {
    "TSELI": ["модель", "h", "диссертация", "окно диссертации", "цель Ж-312", "источник"],
    "STATUSY": ["модель", "h", "статус", "статус проверки", "простая версия", "ссылка на доказательство", "источник"],
    "OCHERED": ["модель", "активные расчёты", "задачи кодера", "следующий этап", "поток", "источник"],
}


@dataclass(frozen=True)
class Line:
    model: str
    h: int
    diss: float
    diss_label: str
    target: float | None
    status: str
    check: str
    simple_id: str
    simple: float | None
    m17: float | None
    d1: float | None


def read_csv(path: Path, name: str) -> tuple[list, list]:
    if not path.exists():
        return [], [f"{name}: нет файла {path.name}"]
    with path.open(encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        probs = [] if rd.fieldnames == HEADS[name] else [f"{name}: шапка {rd.fieldnames} вместо {HEADS[name]}"]
        rows = list(rd)
    return rows, probs


def read_m17(path: Path) -> dict:
    """(ряд, h, окно) -> (М17, D1) или None, если ряда нет (статус не «ок»)."""
    out = {}
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            try:
                v = (float(r["M17"]), float(r["D1"]))
            except ValueError:
                v = None
            ok = r["status"] == "ок" and v is not None and all(math.isfinite(x) for x in v)
            out[(r["model"], int(r["h"]), r["window"])] = v if ok else None
    return out


def _num(s: str, where: str, probs: list, dash: bool = False):
    if dash and s == DASH:
        return None
    try:
        x = float(s)
    except ValueError:
        probs.append(f"{where}: не число «{s}»")
        return None
    if not math.isfinite(x):
        probs.append(f"{where}: не число «{s}»")
        return None
    return x


def _index_mh(rows: list, name: str, probs: list) -> dict:
    idx = {}
    for r in rows:
        if None in r or any(v is None for v in r.values()):
            probs.append(f"{name}: неверное число полей в строке {list(r.values())[:2]}")
            continue
        m, hs = r["модель"], r["h"]
        if m not in MODELS or not hs.isdigit() or int(hs) not in HS:
            probs.append(f"{name}: неизвестная модель или h: {m} / {hs}")
        elif (m, int(hs)) in idx:
            probs.append(f"{name}: повторная строка {m} h={hs}")
        else:
            idx[(m, int(hs))] = r
    for m in MODELS:
        probs += [f"{name}: нет строки {m} h={h}" for h in HS if (m, h) not in idx]
    return idx


def _ochered(rows: list, probs: list) -> dict:
    idx = {}
    for r in rows:
        if None in r or any(v is None for v in r.values()):
            probs.append(f"OCHERED: неверное число полей в строке {list(r.values())[:2]}")
        elif r["модель"] not in MODELS:
            probs.append(f"OCHERED: неизвестная модель {r['модель']}")
        elif r["модель"] in idx:
            probs.append(f"OCHERED: повторная строка {r['модель']}")
        elif r["поток"] not in STREAMS:
            probs.append(f"OCHERED: {r['модель']}: поток «{r['поток']}» не из {STREAMS}")
        else:
            idx[r["модель"]] = r
    probs += [f"OCHERED: нет строки {m}" for m in MODELS if m not in idx]
    return idx


def _diss(m: str, h: int, t: dict, m17: dict, probs: list):
    where = f"{m} h={h}: диссертация"
    label, key = PRINTED[m]
    if t["окно диссертации"] != label:
        probs.append(f"{where}: окно «{t['окно диссертации']}» вместо «{label}»")
    x = _num(t["диссертация"], where, probs)
    row = m17.get((key, h, WINDOW[label]))
    if row is None:
        probs.append(f"{where}: в M17_ALL.csv нет печатного ряда {key}/{h}/{WINDOW[label]}")
    elif x is not None and abs(round(row[1], 3) - x) > 1e-9:
        probs.append(f"{where}: {x} ≠ D1 {key} = {round(row[1], 3)} (M17_ALL.csv)")
    return x, label


def _checks(m: str, h: int, status: str, target, cur, probs: list) -> None:
    where = f"{m} h={h}"
    if status not in STATUSES:
        probs.append(f"{where}: статус «{status}» вне восьми слов блока")
    if status in NEED_RESULT and cur is None:
        probs.append(f"{where}: статус «{status}» без текущего результата М17 full")
    if status == "таргет достигнут":
        if target is None or cur is None:
            probs.append(f"{where}: «таргет достигнут» без цели или без М17")
        elif cur[0] > target:
            probs.append(f"{where}: «таргет достигнут», но М17 {cur[0]:.4f} > цели {target}")


def _line(m: str, h: int, t: dict, s: dict, m17: dict, probs: list) -> Line:
    diss, label = _diss(m, h, t, m17, probs)
    target = _num(t["цель Ж-312"], f"{m} h={h}: цель", probs, dash=True)
    cur = m17.get((CURRENT[m], h, "full"))
    _checks(m, h, s["статус"], target, cur, probs)
    sid, simple = s["простая версия"], None
    if sid != DASH:
        sv = m17.get((sid, h, "full"))
        if sv is None:
            probs.append(f"{m} h={h}: простая версия «{sid}» — нет ряда в M17_ALL.csv (full, ок)")
        else:
            simple = sv[0]
    return Line(m, h, diss if diss is not None else math.nan, label, target, s["статус"], s["статус проверки"],
                sid, simple, cur[0] if cur else None, cur[1] if cur else None)


def assemble(tseli: list, statusy: list, ochered: list, m17: dict) -> tuple[list, dict, list]:
    probs: list = []
    ti, si, oi = _index_mh(tseli, "TSELI", probs), _index_mh(statusy, "STATUSY", probs), _ochered(ochered, probs)
    lines = [_line(m, h, ti[(m, h)], si[(m, h)], m17, probs) for m in MODELS for h in HS if (m, h) in ti and (m, h) in si]
    return lines, oi, probs
