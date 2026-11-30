"""Источники инструмента заморозки горизонта (Р3-FXT): `FIX_READY.md` команд, `KAL/KAL_OSN.csv`, файлы рядов, замыкание кода. Только чтение."""
from __future__ import annotations

import ast
import csv
import re
from pathlib import Path

from ..m7 import spec

ROOT = spec.ROOT
DOCS = ROOT / "docs/otchety/gl3v"
DATA = ROOT / "data/regen/gl3v"
TEAMS = {"T1": ("HAR-J", ("t1", "t1c2", "t1c3", "t1c3b", "t1c4", "t1c5", "t1s", "t1s2", "t1s4", "t1s5")), "T2": ("XGBoost", ("t2", "t2c3", "t2h", "t2s2", "t2s3", "t2s4")),
         "T3": ("LightGBM", ("t3", "t3c3", "t3c4", "t3c5", "t3c6", "us", "t3s2", "t3s3"))}  # t1s, t3c6, us — коды новых версий T1S.S1, US.L4 (Р4-FIX); t1s2, t2s2, t3s2 — S2 (Р5-FIXV); t1s5, t2s3, t2s4, t3s3 — R8 (Р7-FIX8)
KAL_KEY = {"T1-FULL-FINAL": "t1_final", "T2-FULL": "t2", "T2-FULL.r2": "t2", "T3-FULL": "t3"}  # id FIX_READY -> ключ ряда в KAL_OSN; остальные совпадают


def num(s):
    s = re.sub(r"[*`]", "", s or "").strip().replace(",", ".")
    m = re.match(r"-?\d+(\.\d+)?", s)
    return float(m.group()) if m else None


def kl_of(s: str):
    m = re.search(r"[KК][LЛ]\s?(\d(?:b\b)?)", s or "")
    return "KL" + m.group(1) if m else None


def _cols(cells: list) -> dict:
    ix = {}
    for i, c in enumerate(cells):
        lo = c.lower()
        if c == "ряд":
            ix["ser"] = i
        elif c == "версия":
            ix["ver"] = i
        elif c == "входов":
            ix["n"] = i
        elif "кл" in lo and ("выбор" in lo or "вариант" in lo):
            ix["kl"] = i
        elif lo.startswith("м17") and "без" in lo:
            ix["raw"] = i
        elif lo.startswith("м17") and ("с калибровк" in lo or "с кл" in lo) and "dev" not in lo:
            ix["cal"] = i
            ix["klh"] = kl_of(c)
        elif lo.startswith("м17 dev") and "с кл" in lo:
            ix["m17_dev"] = i
        elif lo.startswith("d1 dev") and "с кл" in lo:
            ix["d1_dev"] = i
        elif lo.startswith("d1 full") and "с кл" in lo:
            ix["d1_full"] = i
    return ix


def _roles(label: str) -> list:
    lo = label.replace("*", "").lower().strip()
    if lo.startswith("рекомендованная"):
        return []
    if lo.startswith("точная"):
        return ["exact", "simple"] if "простая" in lo else ["exact"]
    return ["simple"] if lo.startswith("простая") else ["extra:" + label.replace("*", "").strip()]


def parse_ready(text: str) -> dict:
    """{h: {'rows': [версии], 'rec': текст рекомендации или None}} из разделов «## h = N» (первая таблица с колонками «версия», «ряд»)."""
    res, h, ix = {}, None, None
    for ln in text.splitlines():
        m = re.match(r"##\s+h\s*=\s*(\d+)", ln)
        if m:
            h, ix = int(m.group(1)), None
            res[h] = {"rows": [], "rec": None}
        if h is None:
            continue
        rc = re.search(r"екомендованн\w*[^:|]*:\**\s*([^|]*)", ln)
        if rc and res[h]["rec"] is None:
            res[h]["rec"] = rc.group(1).strip()
        cells = [c.strip() for c in ln.strip().strip("|").split("|")] if ln.lstrip().startswith("|") else None
        if cells is None:
            ix = None  # пустая или текстовая строка закрывает таблицу
            continue
        if set("".join(cells)) <= set("-: "):
            continue
        if ix is None and not res[h]["rows"] and "версия" in cells and "ряд" in cells:
            ix = _cols(cells)
        elif ix is not None:
            res[h]["rows"] += _row(cells, ix)
    return res


def _row(cells: list, ix: dict) -> list:
    g = lambda k: cells[ix[k]] if k in ix and ix[k] < len(cells) else ""  # noqa: E731
    sid = re.sub(r"[*`]", "", g("ser")).strip()
    if not sid or sid == "—":
        return []
    kl = kl_of(g("kl")) or ix.get("klh") or "KL0"
    out = []
    for r in _roles(g("ver")):
        out.append({"role": r, "series_id": sid, "n_inputs": num(g("n")), "kl": kl, "m17_full_raw": num(g("raw")), "m17_full_cal": num(g("cal")),
                    "m17_dev": num(g("m17_dev")), "d1_dev": num(g("d1_dev")), "d1_full": num(g("d1_full"))})
    return out


def rec_target(rec: str | None, rows: list):
    """Версия-рекомендация: по слову «простая»/«точная» или по фрагменту id ряда; при тождестве рядов — простая. (строка или None, KL из текста)."""
    if not rec:
        return None, None
    lo = rec.lower()
    head = re.split(r"\s+[—+(]|:", lo)[0].strip()
    pick = [r for r in rows if r["role"] == ("simple" if head.startswith("простая") else "exact")] if head.startswith(("простая", "точная")) else []
    if not pick:
        tok = re.match(r"[\w.-]+", rec)
        pick = [r for r in rows if tok and tok.group().lower() in r["series_id"].lower()]
    pick.sort(key=lambda r: r["role"] != "simple")
    return (pick[0] if pick else None), kl_of(rec)


ALIAS = {"T1-C3-HARC-F": "T1-C3B-HARC-F"}  # побайтно равные файлы, KAL3.md; ряд называется по C3B
KAL3_MODE = "выбор по правилу (24)"  # строки «справочно (КЛ перенесена)» не читаются


def read_kal(path: Path = DOCS / "KAL/KAL_OSN.csv", path3: Path | None = None) -> dict:
    """{(ключ ряда, h): строка}; KAL_OSN, поверх неё строки KAL3_OSN «выбор по правилу (24)» (толкование (37)); пустой словарь, если файлов нет."""
    path3 = Path(path).with_name("KAL3_OSN.csv") if path3 is None else Path(path3)
    out = {}
    for p, only in ((Path(path), None), (path3, KAL3_MODE)):
        if p.exists():
            with open(p, encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    if only is None or r.get("mode") == only:
                        out[(ALIAS.get(r["series"], r["series"]), int(r["h"]))] = r
    return out


def raw_files(sid: str, h: int, data: Path = DATA) -> list:
    """Файлы исходного ряда (зёрна), по образцам имён рядов в `data/regen/gl3v/*`; пусто — нет."""
    for s in (sid, sid + ".full"):
        for pat in (f"{s}_h{h}.parquet", f"{s}_h{h}_s[0-9]*.parquet", f"{s}.h{h}.parquet", f"{s}.h{h}.s[0-9]*.parquet"):
            got = sorted(Path(data).glob("*/" + pat))
            if got:
                return got
    return []


def kal_files(code: str, kl: str, h: int, data: Path = DATA) -> list:
    return [Path(data) / "KAL" / f"KAL.{code}.{kl}.{w}.h{h}.parquet" for w in ("dev", "full")]


def closure(files) -> list:
    """Транзитивное замыкание файлов по импортам внутри `models_v2/gl3v` (как `m7z/gjr_close_run.closure`)."""
    seen, todo = set(), [Path(f).resolve() for f in files]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for n in (x for x in ast.walk(ast.parse(f.read_text(encoding="utf-8"))) if isinstance(x, ast.ImportFrom)):
            base = f.parent
            for _ in range((n.level or 1) - 1):
                base = base.parent
            pkg = (base if n.level else ROOT) / Path(*(n.module or "").split("."))
            cand = [pkg / f"{a.name}.py" for a in n.names] + ([pkg.parent / f"{pkg.name}.py"] if n.module else [])
            todo += [c.resolve() for c in cand if c.exists() and "models_v2/gl3v" in str(c)]
    return sorted(seen)


def code_files(team: str, with_kal: bool) -> list:
    """Замыкание всех модулей пакетов команды (и `kal` для калиброванных версий)."""
    pk = list(TEAMS[team][1]) + (["kal"] if with_kal else [])
    return closure([p for d in pk for p in sorted((ROOT / "models_v2/gl3v" / d).glob("*.py"))])
