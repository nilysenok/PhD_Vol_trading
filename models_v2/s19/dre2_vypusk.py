"""E4b / формат выпуска `"v": "dre-fwd-1"` (`SPEC_E2_E4.md` разд. 4, `DRE/KRITERII.md` разд. 7): строка выпуска дня d, статус даты, sha входов только по дням ≤ d, запись «только дописывание».
Статус: DEVELOPMENT (лист E4b). Запись — через `dre2_io.append_line` (К3); боевой файл `data/dre_fwd/vypusk/dre_fwd.jsonl` создаёт только бегун (`dre2_run`) после шага 15.

Правило статуса (решение координатора, класс B): `prospective` ⇔ запись строки (d, t⁺) сделана строго раньше начала первой торговой сессии любого формата после закрытия основной сессии d
(вечерняя сессия самого d не считается), входы обрезаны по d 18:40, код = заморозке; иначе `retro`. Сбой звена — строка `нет выпуска` без прогнозов.
Начало сессии: будний t⁺ — 06:50 MSK (утренняя); сб/вс между d и t⁺ — 09:50 (формат выходного дня 2026 г.), но только если календарь r3 содержит строку `weekend_trading` на этот день с `announced_at` ≤ d 18:40;
иначе выходной сессией не считается. Календарь не передан (ничего не известно) — консервативно любой сб/вс считается сессией (ошибка в эту сторону лишь делает строку `retro`).
`issued_at` — время по часам непосредственно перед записью (после всех проверок), `started_at` — начало `issue()`. Календарь r3 в `sha_inputs` — только строки с `announced_at` ≤ d 18:40 (`dre2_run.inputs_of`).

API: `VERSION`, `KEYS`, `F_KEYS`, `STATUSES`; `now_msk()`; `first_session_start(d, t_plus_exp, cal=None)`; `status_of(issued_at, d, t_plus_exp, freeze_ok, cal=None)`; `inputs_upto(files, d)`;
`window_info(src, cut)`; `last_row(df, col)`; `refit_of(df)`; `build_record(...)`; `refusal_record(...)`; `validate(rec)`; `read_rows(path)`; `core(rec)`; `write_record(rec, path)`; `append_runlog(row, path)`.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path

import pandas as pd

from models_v2 import daily as D
from models_v2.s19 import dre2_io as IO

VERSION = "dre-fwd-1"
RUNLOG_VERSION = "dre2-runlog-1"
MSK = dt.timezone(dt.timedelta(hours=3))
ST_P, ST_R, ST_N = "prospective", "retro", "нет выпуска"
STATUSES = (ST_P, ST_R, ST_N)
TRIPLE = ("DRe", "DRr", "W9")
F_KEYS = ("DRe", "DRr", "W9", "K1", "K2", "K3", "M", "cfg8", "X1", "W5G", "SRCK", "FA")
REFIT_KEYS = ("cfg8", "W5G", "SRCK", "W1A", "W8", "W9", "DRe", "DRr")
YEARS_KEYS = ("hp_k23", "enc_cfg8", "theta_wa")
KEYS = ("v", "d", "t_plus_exp", "t_plus_changed", "started_at", "issued_at", "status", "status_rule", "before_any_session", "cut", "delay_min", "window", "units", "F", "lnA", "active", "masked",
        "refit", "years", "half", "sha_code", "freeze", "sha_inputs", "arx", "reason")
TIME_KEYS = ("started_at", "issued_at", "delay_min", "status", "status_rule", "before_any_session", "half")      # зависят от момента записи, в «содержимое» повтора не входят
RULE = "prospective ⇔ issued_at < начала первой сессии любого формата после d (06:50 MSK будней t⁺ / 09:50 сб-вс) и код = FREEZE_r3; окончательный статус — по времени коммита строки (KRITERII п. 7)"
HALF = {ST_P: "перспективная", ST_R: "ретро: RV известна, только проверка загрузчика и восстановления (Ж-302 п. 3)", ST_N: None}
UNITS = "%² (RV и σ̂², SCALE 1e4)"
POOL16 = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "TATN", "VTBR")
_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})")


def now_msk() -> dt.datetime:
    """Момент по часам машины, в MSK (+03:00)."""
    return dt.datetime.now(dt.timezone.utc).astimezone(MSK).replace(microsecond=0)


def _day(x) -> pd.Timestamp:
    return pd.Timestamp(x).normalize()


def _weekend_session(c: pd.Timestamp, d: pd.Timestamp, cal) -> bool:
    """Сб/вс c — сессия: календаря нет (ничего не известно) → да; иначе только строка `weekend_trading` с announced_at ≤ d 18:40 (подтверждённость не требуем — консервативно)."""
    if cal is None:
        return True
    r = cal[(pd.to_datetime(cal["date"]) == c) & (cal["kind"] == "weekend_trading")]
    return bool((pd.to_datetime(r["announced_at"]) <= d + pd.Timedelta(hours=18, minutes=40)).any())


def first_session_start(d, t_plus_exp, cal=None) -> dt.datetime:
    """Начало первой торговой сессии любого формата после закрытия основной сессии d: сб/вс между d и t⁺ — 09:50 (если он сессия по календарю r3 к d 18:40), иначе t⁺ 06:50 (MSK)."""
    c, t = _day(d) + pd.Timedelta(days=1), _day(t_plus_exp)
    if t <= _day(d):
        raise IO.Refusal("t⁺ ≤ d: пара не определена")
    while c < t:
        if c.weekday() >= 5 and _weekend_session(c, _day(d), cal):
            return dt.datetime(c.year, c.month, c.day, 9, 50, tzinfo=MSK)
        c += pd.Timedelta(days=1)
    return dt.datetime(t.year, t.month, t.day, 6, 50, tzinfo=MSK)


def status_of(issued_at: dt.datetime, d, t_plus_exp, freeze_ok: bool, cal=None) -> tuple:
    """-> (status, before_any_session). prospective — только если запись раньше начала сессии И код = заморозке; иначе retro. Нет часового пояса — отказ."""
    if issued_at.tzinfo is None:
        raise IO.Refusal("issued_at без часового пояса")
    before = issued_at < first_session_start(d, t_plus_exp, cal)
    return (ST_P if before and freeze_ok else ST_R), bool(before)


def inputs_upto(files: dict, d) -> dict:
    """sha входов только дней ≤ d (№ 178): запись, чьё имя содержит дату позже d, отбрасывается (файл дня d + 1 не меняет строку d)."""
    out = {}
    for p, s in files.items():
        m = _DATE.findall(Path(p).name)
        if m and max(m) > _day(d).date().isoformat():
            continue
        out[str(p)] = s
    return dict(sorted(out.items()))


def window_info(src, cut) -> dict:
    """Окно данных дня d: последний begin и число баров основной сессии d у SBER, IMOEX; у 16 бумаг — минимум последних begin и число бумаг с барами d."""
    d = _day(cut)

    def one(inst):
        b = src.begins(inst, cut)
        m = D.main_session(b)
        return str(b["begin"].max()), int((m["begin"].dt.normalize() == d).sum())

    s, im = one("SBER"), one("IMOEX")
    pl = [one(i) for i in POOL16]
    return {"SBER": {"last_begin": s[0], "n_main_d": s[1]}, "IMOEX": {"last_begin": im[0], "n_main_d": im[1]},
            "pool16": {"min_last_begin": min(p[0] for p in pl), "n_with_d": int(sum(p[1] > 0 for p in pl))}}


def last_row(df: pd.DataFrame, col: str) -> float:
    return float(df[col].iloc[-1])


def refit_of(df: pd.DataFrame) -> str:
    """Дата переоценки последней строки: колонка `refit`, `refit_date` или `refit_R`."""
    for c in ("refit", "refit_date", "refit_R"):
        if c in df.columns:
            return str(pd.Timestamp(df[c].iloc[-1]).date())
    raise IO.Refusal("нет колонки даты переоценки")


def build_record(d, t_plus_exp, t_plus_changed: bool, issued_at: dt.datetime, F: dict, lnA: dict, active: dict, masked: dict, window: dict, refit: dict, years: dict,
                 sha_code: str, freeze: str, sha_inputs: dict, arx: str, freeze_ok: bool, cal=None, started_at: dt.datetime = None) -> dict:
    """Строка выпуска дня d (статус по `status_of`). Уровни σ̂² — в %² (SCALE 1e4); владельцу — проценты (в отчётах)."""
    st, before = status_of(issued_at, d, t_plus_exp, freeze_ok, cal)
    d0 = _day(d)
    delay = round((issued_at - dt.datetime(d0.year, d0.month, d0.day, 18, 50, tzinfo=MSK)).total_seconds() / 60.0, 1)
    rec = {"v": VERSION, "d": str(d0.date()), "t_plus_exp": str(_day(t_plus_exp).date()), "t_plus_changed": bool(t_plus_changed), "started_at": (started_at or issued_at).isoformat(), "issued_at": issued_at.isoformat(),
           "status": st, "status_rule": RULE, "before_any_session": before, "cut": "%sT18:40" % d0.date(), "delay_min": delay, "window": window, "units": UNITS,
           "F": {k: float(F[k]) for k in F_KEYS}, "lnA": {k: float(lnA[k]) for k in TRIPLE}, "active": {k: bool(active[k]) for k in TRIPLE},
           "masked": {k: bool(masked[k]) for k in TRIPLE}, "refit": {k: str(refit[k]) for k in REFIT_KEYS}, "years": {k: int(years[k]) for k in YEARS_KEYS}, "half": HALF[st],
           "sha_code": sha_code, "freeze": freeze, "sha_inputs": inputs_upto(sha_inputs, d), "arx": arx, "reason": None}
    validate(rec)
    return rec


def refusal_record(d, reason: str, issued_at: dt.datetime, sha_code: str = None, freeze: str = None, t_plus_exp=None, started_at: dt.datetime = None) -> dict:
    """Строка `нет выпуска`: без прогнозов, с причиной. Ключи те же, что у строки выпуска."""
    d0 = _day(d)
    rec = {k: None for k in KEYS}
    rec.update(v=VERSION, d=str(d0.date()), t_plus_exp=None if t_plus_exp is None else str(_day(t_plus_exp).date()), started_at=(started_at or issued_at).isoformat(), issued_at=issued_at.isoformat(), status=ST_N, status_rule=RULE,
              cut="%sT18:40" % d0.date(), units=UNITS, sha_code=sha_code, freeze=freeze, reason=str(reason))
    validate(rec)
    return rec


def _finite(x) -> bool:
    return isinstance(x, float) and math.isfinite(x)


def validate(rec: dict) -> None:
    """Набор ключей = `KEYS` (писатель = читатель, № 172); у выпуска все F конечны и > 0, lnA конечны; у отказа — причина и пустые прогнозы."""
    if set(rec) != set(KEYS):
        raise IO.Refusal("ключи строки ≠ KEYS: %s" % sorted(set(rec) ^ set(KEYS)))
    if rec["v"] != VERSION or rec["status"] not in STATUSES:
        raise IO.Refusal("версия или статус строки недопустимы")
    if rec["status"] == ST_N:
        if not rec["reason"] or rec["F"] is not None:
            raise IO.Refusal("нет выпуска: нужна причина и пустые прогнозы")
        return
    if set(rec["F"]) != set(F_KEYS) or not all(_finite(v) and v > 0 for v in rec["F"].values()):
        raise IO.Refusal("F: нет ключа или значение не конечно / ≤ 0 (подстановок нет, Д4)")
    if set(rec["lnA"]) != set(TRIPLE) or not all(_finite(v) for v in rec["lnA"].values()):
        raise IO.Refusal("lnA: нет ключа или значение не конечно")
    if set(rec["refit"]) != set(REFIT_KEYS) or set(rec["years"]) != set(YEARS_KEYS):
        raise IO.Refusal("refit или years: набор ключей ≠ формату")
    if rec["reason"] is not None or not rec["sha_code"] or not rec["freeze"]:
        raise IO.Refusal("выпуск: reason должен быть null, sha кода и заморозки обязательны")


def read_rows(path) -> list:
    p = Path(path)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def core(rec: dict) -> str:
    """«Содержимое» строки для повтора: всё, кроме полей, зависящих от момента записи."""
    return json.dumps({k: v for k, v in rec.items() if k not in TIME_KEYS}, ensure_ascii=False, sort_keys=True)


def write_record(rec: dict, path) -> str:
    """'appended' | 'noop'. Повтор d: то же содержимое (без полей времени) — no-op; иное — отказ. Строки `нет выпуска` выпуск не блокируют (попытка, не результат); повторная отказная с той же причиной — no-op."""
    validate(rec)
    rows = [r for r in read_rows(path) if r["d"] == rec["d"]]
    issued = [r for r in rows if r["status"] != ST_N]
    if rec["status"] == ST_N:
        if issued:
            raise IO.Refusal("d=%s уже выпущен — строка «нет выпуска» запрещена" % rec["d"])
        return "noop" if any(core(r) == core(rec) for r in rows) else IO.append_line(path, rec)
    if issued:
        if all(core(r) == core(rec) for r in issued):
            return "noop"
        raise IO.Refusal("d=%s уже записан иным содержимым — инцидент; в критерий идёт первая строка" % rec["d"])
    return IO.append_line(path, rec)


def append_runlog(row: dict, path) -> str:
    """Журнал времени `dre2-runlog-1` (только дописывание)."""
    if row.get("v") != RUNLOG_VERSION:
        raise IO.Refusal("журнал: версия строки ≠ %s" % RUNLOG_VERSION)
    return IO.append_line(path, row)
