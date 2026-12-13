"""Р7-SVOD10: общие помощники тестов «одна клетка — одно число» (не тест): независимый оракул по манифестам FIX и разбор четырёх материалов — SVOD, COVERAGE, TAB, PRES.

Материалы собираются в памяти (выходы на диск не пишутся): таблицы главы 3 и слайды — из снимка, построенного `tab3.snap.build()` в памяти; их файлов на диске для этого не нужно.
"""
from __future__ import annotations

import csv
import io
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIX = ROOT / "docs/otchety/gl3v/FIX"
HS = (1, 5, 22)
MODELS = ("HAR-J", "XGBoost", "LightGBM")
ALL = MODELS + ("Гибрид",)
HARC = "T1-C3B-HARC-F"


def f4(x: float) -> str:
    return f"{x:.4f}".replace(".", ",")


def kl(s: str) -> str:
    return s.replace("KL", "КЛ")


@lru_cache(maxsize=None)
def manifest(h: int) -> dict:
    return json.loads((FIX / f"FIX_h{h}.json").read_text(encoding="utf-8"))


def oracle() -> dict:
    """(модель, h) -> (текущая М17 четыре знака, версия «id, КЛ текущей», лучшая, версия лучшей); независимый разбор манифеста: рекомендованная и точная версии модели."""
    out = {}
    for h in HS:
        d = manifest(h)
        for m in MODELS:
            vs = [v for v in d["versions"] if v["model"] == m and v["series_id"] != HARC and "контроль HAR-RV" not in v["role"]]
            rec = [v for v in vs if v["recommended"]]
            ex = [v for v in vs if v["role"] == "exact"]
            assert len(rec) == 1 and len(ex) == 1, (m, h)
            out[(m, h)] = (f4(rec[0]["m17_full_cal"]), f"{rec[0]['series_id']}, {kl(rec[0]['kl'])}", f4(ex[0]["m17_full_cal"]), f"{ex[0]['series_id']}, {kl(ex[0]['kl'])}")
        b = d["hybrid"]
        out[("Гибрид", h)] = (f4(b["numbers"]["m17_full"]), f"{b['id']}, {kl(b['kl'])}", f4(b["numbers"]["m17_full"]), f"{b['id']}, {kl(b['kl'])}")
    return out


def release() -> int:
    return manifest(1)["release"]


def _rows(md: str, title_start: str) -> list:
    """Строки markdown-таблицы, следующей за абзацем с началом `title_start`: список списков ячеек."""
    lines, out, on = md.split("\n"), [], False
    for ln in lines:
        if ln.startswith(title_start):
            on = True
        if on and ln.startswith("| ") and "---" not in ln:
            out.append([c.strip() for c in ln.strip().strip("|").split(" | ")])
        elif on and out and not ln.startswith("|"):
            break
    return out[1:]  # без шапки


def svod_cells(text: str) -> dict:
    rows = _rows(text, "## Одна клетка — одно число")
    return {(r[0], int(r[1])): (r[2], r[3], r[4], r[5]) for r in rows}


def cov_cells(csv_text: str) -> dict:
    out = {}
    for r in csv.DictReader(io.StringIO(csv_text)):
        m, h = r["Модель"], int(r["h"].removeprefix("h="))
        cur = r["Лучшая QLIKE"].split(" ")[0] if m == "Гибрид" else r["Рекомендованная QLIKE"].split(" ")[0]
        out[(m, h)] = (cur, r["Версия текущей (рекомендованная)"], r["Лучшая QLIKE"].split(" ")[0], r["Версия лучшей (точная)"])
    return out


def tab_cells(rows: list) -> dict:
    from models_v2.gl3v.tab3 import cell, render
    c = cell.COLS
    return {(r["модель"], int(r["h"])): (render._cell(r[c[2]]), r[c[3]], render._cell(r[c[4]]), r[c[5]]) for r in rows}


def pres_cells(slide7: str) -> dict:
    out = {}
    for r in _rows(slide7, "**Одна клетка — одно число"):
        m = r[0].split(" h")[0]
        h = int(re.match(r"\S+(?: \S+)? h(\d+)", r[0]).group(1))
        out[(m, h)] = (r[1], r[2].strip("`"), r[3], r[4].strip("`"))
    return out


@lru_cache(maxsize=1)
def snapshot_memory() -> dict:
    from models_v2.gl3v.tab3 import snap
    return snap.build()


def pres_overlay(snapshot: dict) -> dict:
    from models_v2.gl3v.tab3 import cell, render
    from models_v2.gl3v.tab3.readers import Inputs
    return {"docs/otchety/gl3v/TAB/TAB3_SNAPSHOT.json": json.dumps(snapshot, ensure_ascii=False),
            "docs/otchety/gl3v/TAB/TAB_ITOG_3.6_CELL.csv": render.to_csv(cell.rows(Inputs(), snapshot), cell.COLS)}


def pres_slide7(snapshot: dict) -> str:
    from models_v2.gl3v.pres import build
    from models_v2.gl3v.pres.src import Src
    return build.render_all(Src(ROOT, pres_overlay(snapshot)))["SLAJD_7.md"]


def pres_texts(snapshot: dict) -> dict:
    from models_v2.gl3v.pres import build
    from models_v2.gl3v.pres.src import Src
    return build.render_all(Src(ROOT, pres_overlay(snapshot)))


@lru_cache(maxsize=1)
def base_pres_texts() -> dict:
    """Слайды по снимку, построенному в памяти (один раз на процесс: сборка слайдов — самая долгая часть)."""
    return pres_texts(snapshot_memory())


def compare(mats: dict, want: dict) -> list:
    """Расхождения материалов с оракулом: клетка, материал, что получено / что ожидалось (число текущей и лучшей, версия текущей и лучшей)."""
    bad = []
    for name, got in mats.items():
        for k, w in want.items():
            if got.get(k) != w:
                bad.append(f"{name} {k}: {got.get(k)} вместо {w}")
    return bad
