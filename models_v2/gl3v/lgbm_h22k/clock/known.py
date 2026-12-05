"""Известные ответы (первая строка счёта) и сверка карточек с REGISTR.md.

`run`: BAG на b = 1…8 — М17 dev 0,459145 (допуск 5·10⁻⁷) и таблица STAC по `H22-63` из сохранённых рядов `data/regen/gl3v_lgbm/h22s/` — строка `STAC_SVODKA.csv` воспроизводится пересчётом
побитно (текст строки, формат %.6f) — кодом `lgbm_h22s.outputs` (импорт). `cards_bad`: sha файлов из REGISTR.md; ряды кандидата не старше регистрации.
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from models_v2.gl3v.lgbm_h22k.clock import store as ST

REPO = ST.REPO
DOC = REPO / "docs/plany/lgbm/gipotezy_h22_r15"
M17_BAG8, TOL = 0.459145, 5e-7


def svodka_line(root, doc: Path | None = None) -> tuple:
    """(пересчитанная строка H22-63, сохранённая строка, М17 BAG8) — из готовых рядов `lgbm_h22s` и `lgbm_h22bag`."""
    from models_v2.gl3v.lgbm_h22s import outputs as O, store as S0
    R = O.compute(root, S0.Mats(root), ["H22-63"])
    mine = O.svodka(R).to_csv(index=False, float_format=O.FMT).splitlines()[1]
    saved = next(ln for ln in (O.DOC / "STAC_SVODKA.csv").read_text().splitlines() if ln.startswith("H22-63,"))
    return mine, saved, R["blocks"]["H22-63"]["m"]["m17_base"]


def run(root) -> int:
    mine, saved, bag8 = svodka_line(root)
    ok8, okrow = abs(bag8 - M17_BAG8) < TOL, mine == saved
    print(f"known: BAG на b = 1…8 М17 dev = {bag8:.6f} (ожидается {M17_BAG8}): {'OK' if ok8 else 'НЕ СОШЛОСЬ'}")
    print(f"known: H22-63 из сохранённых рядов, строка STAC_SVODKA.csv: {'совпала побитно' if okrow else 'НЕ СОВПАЛА'}")
    print(f"known: пересчёт {mine}")
    print("known: DONE" if ok8 and okrow else "known: НЕ СОШЛОСЬ — стоп")
    return 0 if ok8 and okrow else 1


def cards_bad(doc: Path = DOC, data_dir: Path = ST.OUT) -> list:
    """Список расхождений (пусто — OK): sha файлов из REGISTR.md; ряды кандидата не старше регистрации."""
    reg = (Path(doc) / "REGISTR.md").read_text()
    bad = []
    for fid, rel, sha in re.findall(r"^\| (\S+) \| `([^`]+)` \| ([0-9a-f]{64}) \|", reg, re.M):
        p = REPO / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            bad.append(f"{fid}: sha не совпал")
    m = re.search(r"REGISTERED_AT: (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) MSK", reg)
    if not m:
        return bad + ["нет REGISTERED_AT"]
    t0 = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone(timedelta(hours=3))).timestamp()
    if Path(data_dir).exists():
        files = sorted(Path(data_dir).glob("H22-8*.json")) + sorted(Path(data_dir).glob("C8*.json"))
        bad += [f"{p.name}: старше регистрации" for p in files if p.stat().st_mtime < t0]
    return bad
