"""Чтение источников сводных таблиц и правила отказа (Ж-312, разд. 10; Р2-B, толкования (18)–(20))."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, NamedTuple

from . import frz, m7t, povtor, vrf

MODELS = ("GJR-GARCH", "LSTM", "GRU", "HAR-J", "XGBoost", "LightGBM", "Гибрид")  # порядок очереди закрытия (блок, п. 2)
HS = (1, 5, 22)
STATUSES = (
    "ожидает запуска", "выполняется расчёт", "результат получен", "проводится проверка",
    "таргет достигнут", "проводится упрощение", "горизонт завершён", "модель завершена",
)
PENDING = "full не посчитан — ждёт решения владельца"  # гибрид h = 1: на dev принята ступень, full требует закрытых баров ≥ 2022 (вопрос класса A)
SUFFIXES = ("ждёт проверки", "ждёт Р3-HARC")  # к слову «результат получен» через запятую (толкование (29)): «результат получен, ждёт проверки»
VERIFIED = "воспроизведено"  # «таргет достигнут» (толкование (29)) — только если «статус проверки» содержит это слово (и «с замечаниями» его не отменяет)
HARC = "HAR-C (модификация HAR-J)"  # отдельная строка h = 5 (толкование (25)): статус HAR-J она не меняет
HARC_KEY = "T1-C3-HARC-F"
CALIB = "ждёт Р3-КАЛ"  # столбец «с калибровкой» (Ж-313 п. 14), пока нет KAL/KAL_FULL.csv
NEED_RESULT = STATUSES[2:]  # статус «есть результат» без текущего ряда в M17_ALL — отказ
FINISHED = ("горизонт завершён", "модель завершена")  # требуют файла заморозки (`*FREEZE*`) в «ссылке на доказательство»
STREAMS = ("вычислительный", "исследовательский")
DASH = "—"
# ряд M17_ALL.csv — «текущий результат» модели (full и тест 2019, М17 и D1); лучший принятый ряд цикла 3 по ячейкам (модель, h):
# LightGBM h = 22 — F3 (Р2-B п. 7); XGBoost h = 1 — ансамбль зёрен (Р2-B2 п. 2); HAR-J h = 5 — FINAL (HAR-C — отдельная строка, толкование (25))
CURRENT = {"GJR-GARCH": "gjrz", "LSTM": "lstm", "GRU": "gru", "HAR-J": "t1_final", "XGBoost": "t2", "LightGBM": "t3", "Гибрид": "t4_f", HARC: HARC_KEY}
CURRENT_H = {("LightGBM", 22): "T3c3.F3", ("XGBoost", 1): "T2-C3-ENS.full"}
TEST19 = ("GJR-GARCH", "LSTM", "GRU")  # окно диссертации — тест 2019: «текущий, тест 2019» рядом с full (толкование (20))
# печатное число диссертации — ячейка TAB/TAB_CELLS.csv (таблица, строка); воспроизведение — ряд M17_ALL.csv (D1, 3 знака): подпись окна, ряд, окно
PRINT_CELL = {"GJR-GARCH": ("3.6", "GJR-GARCH"), "LSTM": ("3.6", "LSTM"), "GRU": ("3.6", "GRU"),
              "HAR-J": ("3.7", "HAR-J"), "XGBoost": ("3.7", "XGBoost"), "LightGBM": ("3.7", "LightGBM"), "Гибрид": ("3.7", "Гибридная")}
REPRO = {"GJR-GARCH": ("тест 2019", "gjr_t19", "test2019"), "LSTM": ("тест 2019", "lstm_t19", "test2019"), "GRU": ("тест 2019", "gru_t19", "test2019"),
         "HAR-J": ("full D1", "har_pr", "full"), "XGBoost": ("full D1", "xgb_pr", "full"), "LightGBM": ("full D1", "lgb_pr", "full"),
         "Гибрид": ("full D1", "hyb_pr", "full")}
SIMPLE_VARIANT = "наиболее простая, достигающая цели"  # строка U_TABLE.csv
TOL_U = 1e-6  # М17 простой версии: U_TABLE.csv (10 знаков) против M17_ALL.csv (6 знаков)
HEADS = {
    "TSELI": ["модель", "h", "окно диссертации", "цель Ж-312", "источник"],
    "STATUSY": ["модель", "h", "статус", "статус проверки", "простая версия", "ссылка на доказательство", "источник"],
    "OCHERED": ["модель", "активные расчёты", "задачи кодера", "следующий этап", "поток", "источник"],
}


class M(NamedTuple):
    """Строка M17_ALL.csv, нужная сводке."""
    m17: float
    d1: float
    n_rows: int
    loto_max: float
    loto_max_ticker: str


@dataclass(frozen=True)
class Line:
    model: str
    h: int
    diss: float
    diss_label: str
    repro: float | None  # D1 сохранённого печатного ряда, 3 знака
    repro_ok: bool | None  # совпало с печатью
    cur_t19: float | None  # М17 текущего ряда на тесте 2019 (только GJR, LSTM, GRU)
    cur_key: str
    target: float | None
    status: str
    check: str
    simple_id: str
    simple: float | None
    simple_params: int | None
    cur: M | None
    cal_cell: str | None = None  # «С калибровкой» (толкование (30)); None — нет KAL_OSN.csv в источниках
    simple_cell: str | None = None  # «Простая версия» с FIX_READY и калибровкой; None — прежний вывод по U_TABLE.csv
    simple_check: str = ""  # дописка к «Статус проверки»: VERIFY_R3_SIMP
    evidence: str = DASH  # путь из «ссылки на доказательство»
    cal_sel: str = "KL0"  # выбранная калибровка основной спецификации (KL0 — поправка не принята или KAL_OSN.csv нет)
    shown: str = ""  # статус завершения из манифеста заморозки (FIX_h<h>.json); пусто — статус из STATUSY.csv
    repro_note: str = ""  # пометка «воспроизведение» (povtor.py): LSTM/GRU «не воспроизведено…», LightGBM h=5; пусто — «совпало / не совпало с печатью»


def read_csv(path: Path, name: str) -> tuple[list, list]:
    if not path.exists():
        return [], [f"{name}: нет файла {path.name}"]
    with path.open(encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        probs = [] if rd.fieldnames == HEADS[name] else [f"{name}: шапка {rd.fieldnames} вместо {HEADS[name]}"]
        rows = list(rd)
    return rows, probs


def read_m17(path: Path) -> dict:
    """(ряд, h, окно) -> M или None, если ряда нет (статус не «ок»)."""
    out = {}
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            try:
                v = M(float(r["M17"]), float(r["D1"]), int(float(r["n_rows"])), float(r["loto_max"]), r["loto_max_ticker"])
            except ValueError:
                v = None
            ok = r["status"] == "ок" and v is not None and all(math.isfinite(x) for x in v[:2])
            out[(r["model"], int(r["h"]), r["window"])] = v if ok else None
    return out


def read_print(path: Path) -> dict:
    """(таблица, строка, столбец) -> печатное число диссертации (TAB_CELLS.csv; нечисловые ячейки — «+64%» — пропущены)."""
    out = {}
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            try:
                out[(r["таблица"], r["строка"], r["столбец"])] = float(r["диссертация_печать"].replace(",", "."))
            except ValueError:
                pass
    return out


def read_utable(path: Path) -> dict:
    """(id ряда, h) -> (параметры, М17 full) строки «наиболее простая, достигающая цели» U_TABLE.csv."""
    with path.open(encoding="utf-8", newline="") as f:
        return {(r["id"], int(r["h"])): (int(r["params"]), float(r["m17_full"])) for r in csv.DictReader(f) if r["variant"] == SIMPLE_VARIANT}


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
        if m not in MODELS + (HARC,) or not hs.isdigit() or int(hs) not in HS or (m == HARC and hs != "5"):
            probs.append(f"{name}: неизвестная модель или h: {m} / {hs}")
        elif (m, int(hs)) in idx:
            probs.append(f"{name}: повторная строка {m} h={hs}")
        else:
            idx[(m, int(hs))] = r
    for m in MODELS:
        probs += [f"{name}: нет строки {m} h={h}" for h in HS if (m, h) not in idx]
    if (HARC, 5) not in idx:
        probs.append(f"{name}: нет строки {HARC} h=5")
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


def evidence_path(s: str) -> str:
    """Путь из «ссылки на доказательство»: текст до « (» — пометка ряда в скобках к пути не относится."""
    return s.split(" (")[0].strip()


def _printed(m: str, h: int, t: dict, m17: dict, printed: dict, probs: list) -> tuple:
    where = f"{m} h={h}: диссертация"
    label, key, win = REPRO[m]
    if t["окно диссертации"] != label:
        probs.append(f"{where}: окно «{t['окно диссертации']}» вместо «{label}»")
    tab, row = PRINT_CELL[m]
    x = printed.get((tab, row, f"H={h}"))
    if x is None:
        probs.append(f"{where}: в TAB_CELLS.csv нет печатного числа таблицы {tab}, строка {row}, H={h}")
    rep = m17.get((key, h, win))
    if rep is None:
        probs.append(f"{where}: в M17_ALL.csv нет сохранённого ряда {key}/{h}/{win}")
    ok = None if x is None or rep is None else abs(round(rep.d1, 3) - x) < 1e-9
    return (math.nan if x is None else x), label, (None if rep is None else round(rep.d1, 3)), ok


def _checks(m: str, h: int, s: dict, target, cur, exists: Callable, probs: list, cal=None) -> None:
    where, full = f"{m} h={h}", s["статус"]
    status, _, suffix = full.partition(", ")
    if status not in STATUSES + (PENDING,) or (suffix and (status != "результат получен" or suffix not in SUFFIXES)):
        probs.append(f"{where}: статус «{full}» вне восьми слов блока (допустимы «результат получен, {'» и «результат получен, '.join(SUFFIXES)}»)")
    if status in NEED_RESULT and cur is None:
        probs.append(f"{where}: статус «{status}» без текущего результата М17 full")
    if status == "таргет достигнут":
        ref = None if cur is None else (cur.m17 if cal is None or cal.m17 is None else cal.m17)  # (30): основная — ряд плюс выбранная калибровка
        if target is None or cur is None:
            probs.append(f"{where}: «таргет достигнут» без цели или без М17")
        elif ref > target:
            probs.append(f"{where}: «таргет достигнут», но М17 основной спецификации {ref:.4f} > цели {target}")
        if VERIFIED not in s["статус проверки"] or "ждёт" in s["статус проверки"]:
            probs.append(f"{where}: «таргет достигнут» без независимой проверки «{VERIFIED}» (толкование (29))")
        if cal is not None and cal.sel != "KL0" and "VERIFY_KAL" not in s["статус проверки"]:
            probs.append(f"{where}: «таргет достигнут» на калиброванной основной ({cal.sel}) без проверки калибровки VERIFY_KAL (толкование (30))")
    ev = evidence_path(s["ссылка на доказательство"])
    if ev != DASH and not exists(ev):
        probs.append(f"{where}: ссылка на доказательство — нет файла {ev}")
    if status in FINISHED and not (ev != DASH and "FREEZE" in Path(ev).name and exists(ev)):
        probs.append(f"{where}: статус «{status}» без файла заморозки (*FREEZE*) в ссылке на доказательство")


def _simple(m: str, h: int, sid: str, target, m17: dict, utab: dict, probs: list) -> tuple:
    if sid == DASH:
        return None, None
    sv, u = m17.get((sid, h, "full")), utab.get((sid, h))
    if sv is None or u is None:
        probs.append(f"{m} h={h}: простая версия «{sid}» — нет ряда в M17_ALL.csv (full, ок) или строки в U_TABLE.csv")
        return None, None
    if abs(sv.m17 - u[1]) > TOL_U:
        probs.append(f"{m} h={h}: простая версия {sid}: М17 {sv.m17:.6f} в M17_ALL.csv ≠ {u[1]:.6f} в U_TABLE.csv")
    if target is not None and sv.m17 > target:
        probs.append(f"{m} h={h}: простая версия {sid}: М17 {sv.m17:.4f} > цели {target}")
    return sv.m17, u[0]


def _k3(m: str, h: int, key: str, cur, target, simple, params, s: dict, src: dict, probs: list, ov=None) -> tuple:
    """Третий круг (Ж-313 п. 14): (ячейка «С калибровкой», Cal, ячейка «Простая версия», дописка к проверке); без источников — (None, None, None, "")."""
    from . import ext
    where, kal = f"{m} h={h}", src.get("kal")
    cell, cal = (ov.cal, ov.calobj) if ov and ov.cal is not None else ext.cal_cell(where, cur, target, kal, key, h, probs) if kal is not None else (None, None)
    sc, sid = (ov.simple, ov.sid) if ov and ov.simple is not None else (None, None)
    if sc is None and (kal is not None or "fix" in src):
        base = (s["простая версия"], simple, params) if simple is not None else None
        sc, sid = ext.simple_cell(where, base, src.get("fix", {}).get(m), kal or {}, src["m17"], h, probs,
                                 src.get("kal3"), src.get("ref3"))
    return cell, cal, sc, vrf.verify_note(src, m, h, sid if sc not in (None, DASH) else None)


def _line(m: str, h: int, t: dict, s: dict, src: dict, exists: Callable, probs: list) -> Line:
    m17 = src["m17"]
    diss, label, rep, ok = (math.nan, DASH, None, None) if m == HARC else _printed(m, h, t, m17, src["printed"], probs)
    target = _num(t["цель Ж-312"], f"{m} h={h}: цель", probs, dash=True)
    key = CURRENT_H.get((m, h), CURRENT[m])
    cur = m17.get((key, h, "full"))
    ov = m7t.apply(frz.overrides(m, h, target, src, probs), m, s["статус проверки"], src.get("m7t"))
    key, cur = (ov.key, ov.cur) if ov and ov.cur is not None else (key, cur)
    simple, params = _simple(m, h, s["простая версия"], target, m17, src["utab"], probs)
    cell, cal, sc, sck = _k3(m, h, key, cur, target, simple, params, s, src, probs, ov)
    _checks(m, h, s, target, cur, exists, probs, cal)
    t19 = m17.get((key, h, "y2019")) if m in TEST19 else None
    if m in TEST19 and t19 is None:
        probs.append(f"{m} h={h}: нет текущего ряда {key} на окне 2019 (тест 2019) в M17_ALL.csv")
    return Line(m, h, diss, label, rep, ok, None if t19 is None else t19.m17, key, target, s["статус"], s["статус проверки"] + (f"; {ov.note}" if ov and ov.note else ""),
                s["простая версия"], simple, params, cur, cell, sc, sck, evidence_path(s["ссылка на доказательство"]), cal.sel if cal else "KL0", ov.shown if ov else "",
                povtor.note(m, h, ok, diss, rep, src.get("nn")))


def assemble(tseli: list, statusy: list, ochered: list, src: dict, exists: Callable) -> tuple[list, dict, list]:
    """src: {"m17": read_m17, "printed": read_print, "utab": read_utable}; exists(путь от корня) — есть ли файл (для заморозки и доказательств)."""
    probs: list = []
    ti, si, oi = _index_mh(tseli, "TSELI", probs), _index_mh(statusy, "STATUSY", probs), _ochered(ochered, probs)
    order = [(m, h) for m in MODELS for h in HS]
    order.insert(order.index(("HAR-J", 22)) + 1, (HARC, 5))  # HAR-C — сразу после строк HAR-J
    lines = [_line(m, h, ti[(m, h)], si[(m, h)], src, exists, probs) for m, h in order if (m, h) in ti and (m, h) in si]
    return lines, oi, probs
