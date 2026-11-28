"""Р5-FIXR6: версии HAR-J со скачками (лист Р5-HJS4) в манифестах FIX, толкования (101), (107).

Новые версии: `T1S4.h1.R1` (Cj с переобучением раз в 2 года: d, w, m, ln J_t, общий свободный член, КЛ1) и `T1S4.h5.Cjfe` (Cj со свободным членом на бумагу, КЛ1).
Числа — пересчёт из сохранённых рядов `T1s4.<имя>.KL1.{dev,full}.h<h>` (обучения нет); сырой ряд full = f / c, как у `T1S2.R1` в `fix_h_s2`.
Независимой проверки у версий нет (в `S4_FULL.md`: «не проводилась») — статус «ждёт проверки (Р5-V)», роль рекомендованной это не блокирует (как у T1S.S1, US.L4 при выпуске R4).
"""
from __future__ import annotations

import json
from pathlib import Path

KEYS = ["date", "ticker", "rv", "f"]
PENDING = {"status": "ждёт проверки (Р5-V)", "refs": ["независимой проверки версий T1S4 нет (T1/S4/S4_FULL.md); числа — отчёты листа Р5-HJS4, пересчёт из рядов"]}
CONTROL = "extra:контроль HAR-RV, не замена (101)"  # метка строк HAR-RV без компоненты скачков: не роль HAR-J


def _run(name: str, n: int):
    def run(hh: int):
        import pandas as pd  # noqa: PLC0415

        from ..kal import evalu  # noqa: PLC0415
        from ..t1s4 import s4_spec as T  # noqa: PLC0415

        files = [T.series_path(name, "KL0", "dev", hh), T.series_path(name, "KL1", "dev", hh), T.series_path(name, "KL1", "full", hh)]
        cal = pd.read_parquet(files[2])
        L = evalu.pair_L([cal.assign(f=cal["f"] / cal["c"])[KEYS]], [cal[KEYS]])
        return {w: evalu.check(L, hh, w) for w in ("dev", "full")}, files, n, f"пересчёт из ряда T1s4.{name}.KL1.full.h{hh} (сырой f = f / c)", {}
    return run


NEW = {("T1S4.h1.R1", 1): _run("R1", 5), ("T1S4.h5.Cjfe", 5): _run("Cjfe", 21)}  # n_inputs: наклоны + свободные члены (4 + 1; 4 + 17), без калибровки, как у FINAL (25)


def verify(sid: str) -> dict:
    return {"raw": PENDING, "kl": PENDING, "required": PENDING}


def accepted(docs: Path, h: int, sid: str) -> bool:
    """Решение (42) о принятии версии по `T1/S4/decision.json`: шаг с именем версии и `passed`, имя — последний компонент id (`T1S4.h1.R1` → `R1`)."""
    p = Path(docs) / "T1/S4/decision.json"
    name = sid.split(".", 2)[2]
    return p.exists() and any(s.get("cand") == name and s.get("passed") is True for s in json.loads(p.read_text(encoding="utf-8")).get(f"h{h}", {}).get("steps", []))
