"""HARJ-PRIL: охрана (гейт G6). (1) Счётчики отбора `CENTR/SCHET.json` — 4650 / 4527, как до задания; справочный счёт в реестр отбора не записан. (2) Ряды справочного счёта: дата прогноза и дата цели не позже 03.02.2026 (`ct_ohrana.guard_frame`).
(3) В файлах приложения нет дат данных позже 03.02.2026: допустимы только граница отложенной выборки «02.03.2026» и дата работы «06.12.2026». (4) Чтение путей (`ct_ohrana.start` / `report`): запрещённых путей — 0."""
from __future__ import annotations

import re
from datetime import date

import pandas as pd

from models_v2.gl3v.harj_centr import ct_ohrana as OH

from . import pr_build as B, pr_src as R

COUNTERS = (4650, 4527)
LIMIT = date(2026, 2, 3)
ALLOWED = {"02.03.2026", "06.12.2026", "2026-12-06"}
DATE = re.compile(r"\b(\d{2})\.(\d{2})\.(20\d\d)\b|\b(20\d\d)-(\d{2})-(\d{2})\b")


def late_dates(text: str) -> list:
    out = []
    for m in DATE.finditer(text):
        d = m.group(0)
        if d in ALLOWED:
            continue
        y, mo, dd = (int(m.group(3)), int(m.group(2)), int(m.group(1))) if m.group(3) else (int(m.group(4)), int(m.group(5)), int(m.group(6)))
        if date(y, mo, dd) > LIMIT:
            out.append(d)
    return out


def counters() -> list:
    s = R.jsn("CENTR/SCHET.json")["itogo"]
    bad = [] if (s["full"], s["t2019"]) == COUNTERS else [f"SCHET.json: {s['full']} / {s['t2019']}, ожидалось {COUNTERS[0]} / {COUNTERS[1]}"]
    sp = R.jsn("PRILOZHENIE/SCHET_SPRAVKA.json")
    if sp["просмотров"]["в_реестр_отбора"] != 0 or (sp["счётчики_отбора"]["full"], sp["счётчики_отбора"]["t2019"]) != COUNTERS:
        bad.append("SCHET_SPRAVKA.json: справочный счёт записан в реестр отбора или счётчики не те")
    return bad


def series_dates() -> list:
    bad = []
    for kind in ("full", "t2019"):
        for h in R.H:
            fr = pd.read_parquet(R.OUT / f"{R.BASE}.{kind}_h{h}.bez_isklyucheniya.parquet")
            try:
                OH.guard_frame(fr, f"{kind} h{h}")
            except OH.HeldOutError as e:
                bad.append(str(e))
    return bad


def texts_dates() -> list:
    bad = []
    for name in list(B.texts()):
        t = (R.PRIL / name).read_text(encoding="utf-8").replace(R.STATUS, "")
        bad += [f"{name}: дата {d} позже 03.02.2026" for d in late_dates(t)]
    return bad


def run() -> tuple:
    OH.start()
    with OH.patches():
        bad = counters() + series_dates() + texts_dates()
    OH.stop()
    rep = OH.report()
    if rep["n_forbidden"]:
        bad.append(f"открыты запрещённые пути: {rep['forbidden']}")
    return not bad, [("ok" if not bad else "ОШИБКА") + f"; счётчики {COUNTERS[0]} / {COUNTERS[1]}; открыто путей {rep['n_opened']}, запрещённых {rep['n_forbidden']}"] + bad
