"""Перечень сохранённых рядов прежних циклов для `m17_steps` (Р3-M17ALL): обход каталогов, столбцы, реестр, «принято в цикле».

Только чтение. Ряд = (id, h); файлы, различающиеся только зерном (`_s42`, `.s43`), — одни ряд (потери зёрен усредняются, как в `m17_table`).
Обход — `data/regen/gl3v/{T1,T2,T3,T4,M7,U}`; `*.key`, `*.json`, `*.csv`, `cache` — не ряды. Ряды листов следующих кругов (`LATER`) не берутся.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .data import ROOT

R = ROOT / "data/regen/gl3v"
REESTR = ROOT / "docs/otchety/gl3v/REESTR.csv"
TEAMS = ("T1", "T2", "T3", "T4", "M7", "U")
LATER = ("T1-C3B", "KAL", "M7-GJR3")  # ряды Р3-HARC, Р3-КАЛ, Р3-GJR (волна 3): не прежние циклы
PAT = re.compile(r"^(?P<id>.+?)(?:_h|\.h)(?P<h>1|5|22)(?P<rest>.*)\.(?:parquet|pkl)$")
SEED = re.compile(r"[_.]s(\d+)")
RV_COLS, F_COLS = ("rv", "y", "rv_actual"), ("f", "F", "f_es", "rv_pred")
NOT_SERIES = {"C1_unit": "массивы прогнозов шагов цепочки без ключей (дата, бумага); ряды шагов лежат отдельными parquet и учтены там"}


@dataclass
class Spec:
    """Один ряд (id, h): файлы по зёрнам."""
    id: str
    h: int
    team: str
    files: list = field(default_factory=list)  # [(seed, Path)]
    reason: str = ""  # непустая — ряд не считается, причина в строке


def parse(name: str) -> tuple | None:
    """Имя файла -> (id ряда, h, зерно или None) либо None, если не ряд. Тег `.es`/`.grid` остаётся в id."""
    m = PAT.match(name)
    if not m:
        return None
    rest = m["rest"]
    sd = SEED.search(rest)
    tag = SEED.sub("", rest)
    return m["id"] + tag, int(m["h"]), (int(sd[1]) if sd else None)


def _base(sid: str) -> str:
    return next((k for k in NOT_SERIES if sid.startswith(k)), sid.split("_y20")[0])


def discover(root: Path = R, teams=TEAMS) -> list:
    """Все ряды каталогов `teams`, отсортированы по (команда, id, h); ряды из `LATER` пропущены."""
    out: dict = {}
    for t in teams:
        for p in sorted(f for f in (root / t).iterdir() if f.suffix in (".parquet", ".pkl")) if (root / t).is_dir() else []:
            if any(p.name.startswith(x) for x in LATER):
                continue
            pr = parse(p.name)
            if pr is None:
                continue
            sid, h, seed = pr
            sp = out.setdefault((t, sid, h), Spec(sid, h, t))
            sp.files.append((seed, p))
    for (t, sid, h), sp in out.items():
        base = _base(sid)
        if base in NOT_SERIES:
            sp.reason = NOT_SERIES[base]
        elif base.startswith("V1_retrain"):
            sp.reason = "ретрейн V1 по годам: файл содержит части val/test трёх моделей и перекрывающиеся годы, одной ленты ключей нет"
    return [out[k] for k in sorted(out)]


def merged(specs: list) -> list:
    """V1_retrain (по файлу на год) и pkl сводятся к одному ряду-причине на (команда, h)."""
    seen, res = set(), []
    for s in specs:
        if s.reason:
            key = (s.team, _base(s.id), s.h)
            if key in seen:
                continue
            seen.add(key)
            s = Spec(key[1], s.h, s.team, [], s.reason)
        res.append(s)
    return res


def columns(df: pd.DataFrame) -> tuple:
    """Столбцы цели и прогноза в порядке предпочтения; нет — (None, None)."""
    rv = next((c for c in RV_COLS if c in df.columns), None)
    f = next((c for c in F_COLS if c in df.columns), None)
    return rv, f


def load_frame(path: Path) -> pd.DataFrame:
    """Файл ряда -> (date, ticker, rv, f), даты с 2017 (2016 — прогрев). Нет столбцов — ValueError."""
    d = pd.read_parquet(path)
    rv, f = columns(d)
    if rv is None or f is None:
        raise ValueError(f"нет столбцов цели/прогноза в {path.name}: {list(d.columns)}")
    out = d.rename(columns={rv: "rv", f: "f"})[["date", "ticker", "rv", "f"]].copy()
    out["date"] = pd.to_datetime(out["date"])
    return out[out["date"].dt.year >= 2017].reset_index(drop=True)


def reestr_index(path: Path = REESTR) -> dict:
    """id -> (команда, цикл, scope) по первой строке реестра."""
    d = pd.read_csv(path, dtype=str)
    d = d.drop_duplicates("id")
    return {r["id"]: (r["team"], r["cycle"], r["scope"]) for _, r in d.iterrows()}


def reestr_of(sid: str, idx: dict) -> tuple:
    """(строка реестра или None, как найдена). Сначала точный id; затем без тега `.es`/`.grid`; затем родитель сетки T3.C2p*."""
    for cand, how in ((sid, "точный id"), (re.sub(r"\.(es|grid)$", "", sid), "без тега ряда"),
                      (re.sub(r"^(T3c?2?)\.C2p\d+.*", r"T3.C2", sid), "родитель сетки C2")):
        if cand in idx:
            return idx[cand], how
    return None, "нет в реестре по имени"


def accepted_map(root: Path = ROOT / "docs/otchety/gl3v") -> dict:
    """(id ряда, h) -> текст «принято в цикле» там, где отчёты цикла дают машинно читаемый итог (T1: `phaseB_chain.csv`; итоговые ряды SVOD).
    Остальным — не определено (разбор отчётов T2–T4 цепочками не сделан; в таблице так и написано)."""
    acc: dict = {}
    for c in (1, 2):
        p = root / f"T1/C{c}/phaseB_chain.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p, dtype=str)
        for _, r in d[d["kept"] == "True"].iterrows():
            if r["stage"] in ("FINAL", "FINAL2"):
                acc[(f"T1-C{c}-B0" if c == 2 else "T1-FULL-FINAL", int(r["h"]))] = f"итог цепочки цикла {c} (phaseB_chain.csv)"
            else:
                acc[(f"T1-C{c}-{r['variant']}", int(r["h"]))] = f"ступень принята в цепочке цикла {c} (phaseB_chain.csv)"
    for key, src in (("T1-C3-HARC-F", "T1/C3/C3_FULL.md"), ("T2-C3-ENS.full", "T2/C3/C3_FULL.md"), ("T3c3.F3", "T3/C3/C3_FULL.md")):
        for h in (1, 5, 22):
            acc[(key, h)] = f"итоговый ряд цикла 3 ({src})"
    return acc


def accepted(sid: str, h: int, acc: dict) -> str:
    return acc.get((sid, h), "не определено машинно")

